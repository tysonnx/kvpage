use crate::error::{Error, Result};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::{self, NonNull};
use std::sync::Mutex;

pub type BlockId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockLocation {
    Ram(u32),
    Disk {
        segment_id: u32,
        offset: u64,
        raw_len: u32,
        stored_len: u32,
        compressed: bool,
    },
    Free,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockMetadata {
    pub pin_count: u32,
    pub ref_count: u32,
    pub last_access: u64,
    pub content_hash: u64,
    pub location: BlockLocation,
}

struct Slot {
    metadata: BlockMetadata,
    next_free: Option<usize>,
}

struct State {
    slots: Vec<Slot>,
    free_head: Option<usize>,
}

pub struct Slab {
    base: NonNull<u8>,
    layout: Layout,
    block_bytes: usize,
    stride: usize,
    block_count: usize,
    state: Mutex<State>,
}

impl Slab {
    pub fn new(block_bytes: usize, block_count: usize) -> Result<Self> {
        if block_bytes == 0 || block_count == 0 {
            return Err(Error::InvalidInput("slab dimensions must be nonzero"));
        }
        let stride = block_bytes
            .checked_add(63)
            .map(|size| size & !63)
            .ok_or(Error::InvalidInput("slab stride overflow"))?;
        let size = stride
            .checked_mul(block_count)
            .ok_or(Error::InvalidInput("slab size overflow"))?;
        let layout = Layout::from_size_align(size, 64)
            .map_err(|_| Error::InvalidInput("invalid slab layout"))?;
        if block_count > u32::MAX as usize {
            return Err(Error::InvalidInput("too many slab blocks"));
        }
        // safety: the layout was validated before allocation, and the allocation is
        // owned by this slab and released with the same layout in `drop`.
        let base = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(Error::OutOfMemory)?;

        let mut slots = Vec::with_capacity(block_count);
        for index in 0..block_count {
            slots.push(Slot {
                metadata: BlockMetadata {
                    pin_count: 0,
                    ref_count: 0,
                    last_access: 0,
                    content_hash: 0,
                    location: BlockLocation::Free,
                },
                next_free: (index + 1 < block_count).then_some(index + 1),
            });
        }

        Ok(Self {
            base,
            layout,
            block_bytes,
            stride,
            block_count,
            state: Mutex::new(State {
                slots,
                free_head: Some(0),
            }),
        })
    }

    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    pub fn block_count(&self) -> usize {
        self.block_count
    }

    pub fn alloc_block(&self) -> Result<BlockId> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Self::take_free_slot(&mut state)
    }

    pub fn fork_block(&self, source: BlockId) -> Result<BlockId> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let source_index = self.checked_index(source)?;
        let source_slot = &state.slots[source_index];
        if source_slot.metadata.location == BlockLocation::Free {
            return Err(Error::InvalidBlock);
        }
        if source_slot.metadata.ref_count < 2 {
            return Err(Error::InvalidState(
                "copy-on-write requires shared ownership",
            ));
        }
        let source_metadata = source_slot.metadata;
        let target = Self::take_free_slot(&mut state)?;
        let target_index = target as usize;
        // safety: both checked slot indices are within the allocated slab, and each stride is
        // within the allocation's checked total size.
        let source_ptr = unsafe { self.base.as_ptr().add(source_index * self.stride) };
        // safety: the target slot was just removed from the free list and is within the slab.
        let target_ptr = unsafe { self.base.as_ptr().add(target_index * self.stride) };
        // safety: source and target are distinct slots, and `block_bytes` fits in each stride.
        unsafe {
            ptr::copy_nonoverlapping(source_ptr, target_ptr, self.block_bytes);
        }
        state.slots[source_index].metadata.ref_count -= 1;
        state.slots[target_index].metadata.last_access = source_metadata.last_access;
        state.slots[target_index].metadata.content_hash = source_metadata.content_hash;
        Ok(target)
    }

    pub fn retain(&self, block: BlockId) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        let slot = &mut state.slots[index];
        if slot.metadata.location == BlockLocation::Free {
            return Err(Error::InvalidBlock);
        }
        slot.metadata.ref_count = slot
            .metadata
            .ref_count
            .checked_add(1)
            .ok_or(Error::InvalidState("reference count overflow"))?;
        Ok(())
    }

    pub fn release(&self, block: BlockId) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        let slot = &mut state.slots[index];
        if slot.metadata.location == BlockLocation::Free || slot.metadata.ref_count == 0 {
            return Err(Error::InvalidState("block has no reference to release"));
        }
        slot.metadata.ref_count -= 1;
        Self::recycle_if_unused(&mut state, index);
        Ok(())
    }

    pub fn pin(&self, block: BlockId) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        let slot = &mut state.slots[index];
        if slot.metadata.location == BlockLocation::Free {
            return Err(Error::InvalidBlock);
        }
        slot.metadata.pin_count = slot
            .metadata
            .pin_count
            .checked_add(1)
            .ok_or(Error::InvalidState("pin count overflow"))?;
        Ok(())
    }

    pub fn unpin(&self, block: BlockId) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        let slot = &mut state.slots[index];
        if slot.metadata.location == BlockLocation::Free || slot.metadata.pin_count == 0 {
            return Err(Error::InvalidState("block has no pin to release"));
        }
        slot.metadata.pin_count -= 1;
        Self::recycle_if_unused(&mut state, index);
        Ok(())
    }

    pub fn set_location(&self, block: BlockId, location: BlockLocation) -> Result<()> {
        if location == BlockLocation::Free {
            return Err(Error::InvalidInput("free location is managed by the slab"));
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        let metadata = &mut state.slots[index].metadata;
        if metadata.location == BlockLocation::Free {
            return Err(Error::InvalidBlock);
        }
        metadata.location = location;
        Ok(())
    }

    pub fn set_access_and_hash(
        &self,
        block: BlockId,
        last_access: u64,
        content_hash: u64,
    ) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        let metadata = &mut state.slots[index].metadata;
        if metadata.location == BlockLocation::Free {
            return Err(Error::InvalidBlock);
        }
        metadata.last_access = last_access;
        metadata.content_hash = content_hash;
        Ok(())
    }

    pub fn metadata(&self, block: BlockId) -> Result<BlockMetadata> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        let metadata = state.slots[index].metadata;
        if metadata.location == BlockLocation::Free {
            return Err(Error::InvalidBlock);
        }
        Ok(metadata)
    }

    pub fn block_ptr(&self, block: BlockId) -> Result<*mut u8> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let index = self.checked_index(block)?;
        if state.slots[index].metadata.location == BlockLocation::Free {
            return Err(Error::InvalidBlock);
        }
        // safety: `checked_index` bounds the slot and the checked slab allocation covers every
        // `stride`-sized slot.
        Ok(unsafe { self.base.as_ptr().add(index * self.stride) })
    }

    /// returns an exclusive view into the selected physical slot.
    ///
    /// # safety
    ///
    /// previously returned raw pointers to this slot must not be accessed while
    /// the mutable slice is alive.
    #[allow(clippy::missing_safety_doc)]
    pub unsafe fn block_slice_mut(&mut self, block: BlockId) -> Result<&mut [u8]> {
        let pointer = self.block_ptr(block)?;
        // safety: the pointer names a live slab slot; the exclusive `&mut self` borrow prevents
        // safe aliases, and the caller's safety contract excludes outstanding raw-pointer access.
        Ok(unsafe { std::slice::from_raw_parts_mut(pointer, self.block_bytes) })
    }

    fn checked_index(&self, block: BlockId) -> Result<usize> {
        let index = block as usize;
        if index < self.block_count {
            Ok(index)
        } else {
            Err(Error::InvalidBlock)
        }
    }

    fn take_free_slot(state: &mut State) -> Result<BlockId> {
        let index = state.free_head.ok_or(Error::OutOfMemory)?;
        let slot = &mut state.slots[index];
        state.free_head = slot.next_free;
        slot.next_free = None;
        slot.metadata = BlockMetadata {
            pin_count: 0,
            ref_count: 1,
            last_access: 0,
            content_hash: 0,
            location: BlockLocation::Ram(index as u32),
        };
        Ok(index as BlockId)
    }

    fn recycle_if_unused(state: &mut State, index: usize) {
        let slot = &mut state.slots[index];
        if slot.metadata.ref_count == 0 && slot.metadata.pin_count == 0 {
            slot.metadata.location = BlockLocation::Free;
            slot.metadata.last_access = 0;
            slot.metadata.content_hash = 0;
            slot.next_free = state.free_head;
            state.free_head = Some(index);
        }
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        // safety: `base` came from `alloc_zeroed` with this exact stored layout and has not been
        // deallocated elsewhere.
        unsafe {
            dealloc(self.base.as_ptr(), self.layout);
        }
    }
}

// safety: ownership of the allocation moves with the slab, and all metadata access is synchronized.
unsafe impl Send for Slab {}
// safety: metadata is mutex-protected; accessing returned raw pointers requires caller-side unsafe
// code and is governed by the pointer and pin contracts.
unsafe impl Sync for Slab {}
