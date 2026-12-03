use crate::error::{Error, Result};
use crate::io_worker::{Completion, IoJob, IoWorker, PrefetchBlock, SpillBlock};
use crate::radix::{PrefixMatchView, RadixTree};
use crate::segment::{DiskLocation, SegmentStore};
use crate::slab::{BlockId, Slab};
use std::path::PathBuf;
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

const SHARD_BITS: u32 = 8;
const LOCAL_ID_MASK: u32 = 0x00ff_ffff;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub num_shards: usize,
    pub blocks_per_shard: usize,
    pub max_logical_blocks_per_shard: usize,
    pub block_bytes: usize,
    pub block_tokens: usize,
    pub spill_dir: PathBuf,
    pub max_segment_bytes: u64,
    pub io_queue_capacity: usize,
    pub background_spill: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            num_shards: 4,
            blocks_per_shard: 64,
            max_logical_blocks_per_shard: 512,
            block_bytes: 4096,
            block_tokens: 16,
            spill_dir: std::env::temp_dir().join("kvpage"),
            max_segment_bytes: 64 * 1024 * 1024,
            io_queue_capacity: 256,
            background_spill: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MatchResult {
    block_ids: Option<Arc<[BlockId]>>,
    pub block_count: usize,
    pub matched_tokens: usize,
}

impl MatchResult {
    pub fn block_ids(&self) -> &[BlockId] {
        self.block_ids
            .as_deref()
            .map(|block_ids| &block_ids[..self.block_count])
            .unwrap_or(&[])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineStats {
    pub hits: u64,
    pub misses: u64,
    pub cow_forks: u64,
    pub disk_spills: u64,
    pub disk_reloads: u64,
    pub prefetch_hits: u64,
    pub compression_ratio: f64,
    pub active_ram_bytes: u64,
    pub active_disk_bytes: u64,
}

enum Residence {
    Free,
    Ram(u32),
    Disk(DiskLocation),
    Spilling(Arc<Completion>),
    Prefetching(DiskLocation, Arc<Completion>),
    Failed,
}

struct BlockRecord {
    valid: bool,
    residence: Residence,
    // a pin prevents slot reuse; references decide whether a branch needs its own copy.
    pin_count: u32,
    ref_count: u32,
    last_access: u64,
    content_hash: u64,
}

impl BlockRecord {
    fn free() -> Self {
        Self {
            valid: false,
            residence: Residence::Free,
            pin_count: 0,
            ref_count: 0,
            last_access: 0,
            content_hash: 0,
        }
    }
}

struct Shard {
    slab: Slab,
    radix: RadixTree,
    segment: SegmentStore,
    records: Vec<BlockRecord>,
    free_logical: Vec<u32>,
}

impl Shard {
    fn new(config: &EngineConfig, shard_id: usize) -> Result<Self> {
        let segment_dir = config.spill_dir.join(format!("shard_{shard_id:03}"));
        let segment = SegmentStore::open(&segment_dir, config.max_segment_bytes)?;
        let records = std::iter::repeat_with(BlockRecord::free)
            .take(config.max_logical_blocks_per_shard)
            .collect();
        let free_logical = (0..config.max_logical_blocks_per_shard)
            .rev()
            .map(|index| index as u32)
            .collect();
        Ok(Self {
            slab: Slab::new(config.block_bytes, config.blocks_per_shard)?,
            radix: RadixTree::new(config.block_tokens)?,
            segment,
            records,
            free_logical,
        })
    }
}

struct Counters {
    hits: AtomicU64,
    misses: AtomicU64,
    cow_forks: AtomicU64,
    disk_spills: AtomicU64,
    disk_reloads: AtomicU64,
    prefetch_hits: AtomicU64,
    raw_bytes: AtomicU64,
    stored_bytes: AtomicU64,
    clock: AtomicU64,
    next_shard: AtomicUsize,
}

struct SharedEngine {
    shards: Vec<Mutex<Shard>>,
    // route and ownership edits serialize so a cow split cannot observe a half-updated refcount.
    ownership: Mutex<()>,
    block_bytes: usize,
    block_tokens: usize,
    background_spill: bool,
    counters: Counters,
}

pub struct KvEngine {
    io_worker: IoWorker,
    shared: Arc<SharedEngine>,
}

impl KvEngine {
    pub fn new(config: EngineConfig) -> Result<Self> {
        validate_config(&config)?;
        let mut shards = Vec::with_capacity(config.num_shards);
        for shard_id in 0..config.num_shards {
            shards.push(Mutex::new(Shard::new(&config, shard_id)?));
        }
        let shared = Arc::new(SharedEngine {
            shards,
            ownership: Mutex::new(()),
            block_bytes: config.block_bytes,
            block_tokens: config.block_tokens,
            background_spill: config.background_spill,
            counters: Counters {
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                cow_forks: AtomicU64::new(0),
                disk_spills: AtomicU64::new(0),
                disk_reloads: AtomicU64::new(0),
                prefetch_hits: AtomicU64::new(0),
                raw_bytes: AtomicU64::new(0),
                stored_bytes: AtomicU64::new(0),
                clock: AtomicU64::new(1),
                next_shard: AtomicUsize::new(0),
            },
        });
        let worker_shared = Arc::clone(&shared);
        let io_worker = IoWorker::new(config.io_queue_capacity, move |job| {
            process_io_job(&worker_shared, job)
        })?;
        Ok(Self { io_worker, shared })
    }

    pub fn alloc_block(&self) -> Result<BlockId> {
        // relaxed ordering assigns an atomic shard turn; the selected shard mutex protects allocation state.
        let shard_id = self
            .shared
            .counters
            .next_shard
            .fetch_add(1, Ordering::Relaxed)
            % self.shared.shards.len();
        allocate_local(&self.shared, &self.io_worker, shard_id)
    }

    pub fn alloc_block_on_shard(&self, shard_hint: usize) -> Result<BlockId> {
        let shard_id = shard_hint % self.shared.shards.len();
        allocate_local(&self.shared, &self.io_worker, shard_id)
    }

    pub fn block_bytes(&self) -> usize {
        self.shared.block_bytes
    }

    pub fn block_tokens(&self) -> usize {
        self.shared.block_tokens
    }

    pub fn shard_count(&self) -> usize {
        self.shared.shards.len()
    }

    /// the pointer stays valid only while at least one pin protects its physical slot.
    pub fn block_ptr_if_pinned(&self, block_id: BlockId) -> Result<*mut u8> {
        let (shard_id, local_id) = decode_block_id(&self.shared, block_id)?;
        let shard = lock_shard(&self.shared, shard_id);
        let record = shard
            .records
            .get(local_id)
            .filter(|record| record.valid && record.pin_count != 0)
            .ok_or(Error::InvalidState(
                "block must remain pinned while using its pointer",
            ))?;
        let slot = resident_slot(record)?;
        shard.slab.block_ptr(slot)
    }

    pub fn write_block(&self, block_id: BlockId, bytes: &[u8]) -> Result<()> {
        if bytes.len() > self.shared.block_bytes {
            return Err(Error::InvalidInput("block payload exceeds slab block size"));
        }
        self.pin_block(block_id)?;
        let write_result = (|| {
            let (shard_id, local_id) = decode_block_id(&self.shared, block_id)?;
            let mut shard = lock_shard(&self.shared, shard_id);
            let slot = resident_slot(&shard.records[local_id])?;
            write_slot(&shard.slab, slot, self.shared.block_bytes, bytes)?;
            let pointer = shard.slab.block_ptr(slot)?;
            // safety: the resident slot is allocated in the slab and the shard lock prevents it
            // from being recycled while this slice is read.
            let hash =
                hash_bytes(unsafe { slice::from_raw_parts(pointer, self.shared.block_bytes) });
            let access = next_access(&self.shared);
            let record = &mut shard.records[local_id];
            record.content_hash = hash;
            record.last_access = access;
            shard.slab.set_access_and_hash(slot, access, hash)?;
            Ok(())
        })();
        let unpin_result = self.unpin_block(block_id);
        match (write_result, unpin_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), _) => Err(error),
            (Ok(()), Err(error)) => Err(error),
        }
    }

    pub fn read_block(&self, block_id: BlockId) -> Result<Vec<u8>> {
        self.pin_block(block_id)?;
        let read_result = (|| {
            let (shard_id, local_id) = decode_block_id(&self.shared, block_id)?;
            let shard = lock_shard(&self.shared, shard_id);
            let slot = resident_slot(&shard.records[local_id])?;
            let pointer = shard.slab.block_ptr(slot)?;
            // safety: the resident slot is allocated in the slab and the shard lock prevents it
            // from being recycled while the bytes are copied.
            Ok(unsafe { slice::from_raw_parts(pointer, self.shared.block_bytes) }.to_vec())
        })();
        let unpin_result = self.unpin_block(block_id);
        match (read_result, unpin_result) {
            (Ok(bytes), Ok(())) => Ok(bytes),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    pub fn insert_prefix(&self, tokens: &[u32], block_ids: &[BlockId]) -> Result<()> {
        if tokens.is_empty()
            || !tokens.len().is_multiple_of(self.shared.block_tokens)
            || tokens.len() / self.shared.block_tokens != block_ids.len()
        {
            return Err(Error::InvalidInput(
                "prefix token and block counts do not match",
            ));
        }
        let _ownership = self
            .shared
            .ownership
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (index, &block_id) in block_ids.iter().enumerate() {
            if let Err(error) = increment_reference(&self.shared, block_id) {
                for &retained_id in &block_ids[..index] {
                    let _ = decrement_reference(&self.shared, retained_id);
                }
                return Err(error);
            }
        }

        let shard_id = route_shard(&self.shared, tokens);
        let insertion = lock_shard(&self.shared, shard_id)
            .radix
            .insert_prefix(tokens, block_ids);
        if let Err(error) = insertion {
            for &block_id in block_ids {
                let _ = decrement_reference(&self.shared, block_id);
            }
            return Err(error);
        }
        Ok(())
    }

    /// the route lock is released before block locks are acquired, so shared prefixes cannot create a cross-shard lock cycle.
    pub fn match_prefix(&self, tokens: &[u32]) -> Result<MatchResult> {
        let shard_id = route_shard(&self.shared, tokens);
        let view: Option<PrefixMatchView> = lock_shard(&self.shared, shard_id)
            .radix
            .match_prefix_view(tokens);
        let Some(view) = view else {
            self.shared.counters.misses.fetch_add(1, Ordering::Relaxed);
            return Ok(MatchResult {
                block_ids: None,
                block_count: 0,
                matched_tokens: 0,
            });
        };
        let block_count = view.block_count.min(view.block_ids.len());
        for (pinned, &block_id) in view.block_ids[..block_count].iter().enumerate() {
            if let Err(error) = self.pin_block(block_id) {
                for &pinned_id in &view.block_ids[..pinned] {
                    let _ = self.unpin_block(pinned_id);
                }
                self.shared.counters.misses.fetch_add(1, Ordering::Relaxed);
                return Err(error);
            }
        }
        if block_count == 0 {
            self.shared.counters.misses.fetch_add(1, Ordering::Relaxed);
        } else {
            self.shared.counters.hits.fetch_add(1, Ordering::Relaxed);
        }
        Ok(MatchResult {
            block_ids: Some(view.block_ids),
            block_count,
            matched_tokens: view.matched_tokens,
        })
    }

    pub fn prefetch_prefix(&self, tokens: &[u32]) -> Result<usize> {
        let shard_id = route_shard(&self.shared, tokens);
        let Some(view) = lock_shard(&self.shared, shard_id)
            .radix
            .match_prefix_view(tokens)
        else {
            return Ok(0);
        };
        let mut queued = 0;
        for &block_id in &view.block_ids[..view.block_count.min(view.block_ids.len())] {
            let (owner_shard, local_id) = decode_block_id(&self.shared, block_id)?;
            let mut shard = lock_shard(&self.shared, owner_shard);
            let location = match shard.records[local_id].residence {
                Residence::Disk(location) => location,
                Residence::Ram(_)
                | Residence::Spilling(_)
                | Residence::Prefetching(_, _)
                | Residence::Failed
                | Residence::Free => continue,
            };
            let job = IoJob::PrefetchBlock(PrefetchBlock {
                shard_id: owner_shard as u32,
                block_id,
                disk_loc: location,
            });
            if let Ok(completion) = self.io_worker.try_submit(job) {
                shard.records[local_id].residence = Residence::Prefetching(location, completion);
                queued += 1;
            }
        }
        Ok(queued)
    }

    pub fn fork_block(&self, block_id: BlockId) -> Result<BlockId> {
        let _ownership = self
            .shared
            .ownership
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (shard_id, local_id) = decode_block_id(&self.shared, block_id)?;
        self.pin_block(block_id)?;
        let references = {
            let shard = lock_shard(&self.shared, shard_id);
            shard.records[local_id].ref_count
        };
        if references <= 1 {
            self.unpin_block(block_id)?;
            return Ok(block_id);
        }

        let forked = match allocate_local(&self.shared, &self.io_worker, shard_id) {
            Ok(block_id) => block_id,
            Err(error) => {
                let _ = self.unpin_block(block_id);
                return Err(error);
            }
        };
        let (_, forked_local) = decode_block_id(&self.shared, forked)?;
        {
            let mut shard = lock_shard(&self.shared, shard_id);
            let source_slot = resident_slot(&shard.records[local_id])?;
            let target_slot = resident_slot(&shard.records[forked_local])?;
            let source_ptr = shard.slab.block_ptr(source_slot)?;
            let target_ptr = shard.slab.block_ptr(target_slot)?;
            // safety: both slots are live under the shard lock, and distinct slab slots cannot
            // overlap for `block_bytes`.
            unsafe {
                ptr::copy_nonoverlapping(source_ptr, target_ptr, self.shared.block_bytes);
            }
            let access = next_access(&self.shared);
            let source_hash = shard.records[local_id].content_hash;
            shard.records[forked_local].content_hash = source_hash;
            shard.records[forked_local].ref_count = 1;
            shard.records[forked_local].last_access = access;
            shard
                .slab
                .set_access_and_hash(target_slot, access, source_hash)?;
        }

        let mut replaced = false;
        for candidate_shard in 0..self.shared.shards.len() {
            if lock_shard(&self.shared, candidate_shard)
                .radix
                .replace_one_block(block_id, forked)
            {
                replaced = true;
                break;
            }
        }
        if !replaced {
            let _ = self.unpin_block(block_id);
            return Err(Error::InvalidState(
                "shared block is not present in a prefix route",
            ));
        }
        {
            let mut shard = lock_shard(&self.shared, shard_id);
            shard.records[local_id].ref_count -= 1;
        }
        self.unpin_block(block_id)?;
        self.shared
            .counters
            .cow_forks
            .fetch_add(1, Ordering::Relaxed);
        Ok(forked)
    }

    pub fn pin_block(&self, block_id: BlockId) -> Result<()> {
        let (shard_id, local_id) = decode_block_id(&self.shared, block_id)?;
        loop {
            let mut shard = lock_shard(&self.shared, shard_id);
            let record = shard
                .records
                .get(local_id)
                .filter(|record| record.valid)
                .ok_or(Error::InvalidBlock)?;
            match &record.residence {
                Residence::Ram(_) => {
                    let access = next_access(&self.shared);
                    let slot = resident_slot(record)?;
                    let record = &mut shard.records[local_id];
                    record.pin_count = record
                        .pin_count
                        .checked_add(1)
                        .ok_or(Error::InvalidState("pin count overflow"))?;
                    record.last_access = access;
                    let content_hash = record.content_hash;
                    shard.slab.set_access_and_hash(slot, access, content_hash)?;
                    return Ok(());
                }
                Residence::Disk(_) => {
                    ensure_resident_locked(&self.shared, &mut shard, shard_id, local_id)?;
                }
                Residence::Spilling(completion) | Residence::Prefetching(_, completion) => {
                    let completion = Arc::clone(completion);
                    drop(shard);
                    completion.wait()?;
                }
                Residence::Failed => return Err(Error::InvalidState("block spill failed")),
                Residence::Free => return Err(Error::InvalidBlock),
            }
        }
    }

    pub fn unpin_block(&self, block_id: BlockId) -> Result<()> {
        let (shard_id, local_id) = decode_block_id(&self.shared, block_id)?;
        let mut shard = lock_shard(&self.shared, shard_id);
        let record = shard
            .records
            .get_mut(local_id)
            .filter(|record| record.valid)
            .ok_or(Error::InvalidBlock)?;
        if record.pin_count == 0 {
            return Err(Error::InvalidState("block has no pin to release"));
        }
        record.pin_count -= 1;
        Ok(())
    }

    pub fn stats(&self) -> EngineStats {
        let mut active_ram_bytes = 0_u64;
        let mut active_disk_bytes = 0_u64;
        for shard in &self.shared.shards {
            let shard = shard
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for record in shard.records.iter().filter(|record| record.valid) {
                match record.residence {
                    Residence::Ram(_) => {
                        active_ram_bytes += self.shared.block_bytes as u64;
                    }
                    Residence::Disk(location) => {
                        active_disk_bytes += u64::from(location.stored_len);
                    }
                    Residence::Spilling(_) | Residence::Prefetching(_, _) => {}
                    Residence::Failed | Residence::Free => {}
                }
            }
        }
        let raw_bytes = self.shared.counters.raw_bytes.load(Ordering::Relaxed);
        let stored_bytes = self.shared.counters.stored_bytes.load(Ordering::Relaxed);
        EngineStats {
            hits: self.shared.counters.hits.load(Ordering::Relaxed),
            misses: self.shared.counters.misses.load(Ordering::Relaxed),
            cow_forks: self.shared.counters.cow_forks.load(Ordering::Relaxed),
            disk_spills: self.shared.counters.disk_spills.load(Ordering::Relaxed),
            disk_reloads: self.shared.counters.disk_reloads.load(Ordering::Relaxed),
            prefetch_hits: self.shared.counters.prefetch_hits.load(Ordering::Relaxed),
            compression_ratio: if raw_bytes == 0 {
                1.0
            } else {
                stored_bytes as f64 / raw_bytes as f64
            },
            active_ram_bytes,
            active_disk_bytes,
        }
    }
}

fn validate_config(config: &EngineConfig) -> Result<()> {
    if config.num_shards == 0
        || config.num_shards > 1 << SHARD_BITS
        || config.blocks_per_shard == 0
        || config.max_logical_blocks_per_shard == 0
        || config.max_logical_blocks_per_shard > LOCAL_ID_MASK as usize + 1
        || config.block_bytes == 0
        || config.block_tokens == 0
        || config.io_queue_capacity == 0
    {
        return Err(Error::InvalidInput("invalid engine dimensions"));
    }
    Ok(())
}

fn lock_shard(shared: &SharedEngine, shard_id: usize) -> MutexGuard<'_, Shard> {
    shared.shards[shard_id]
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn decode_block_id(shared: &SharedEngine, block_id: BlockId) -> Result<(usize, usize)> {
    let shard_id = (block_id >> (32 - SHARD_BITS)) as usize;
    let local_id = (block_id & LOCAL_ID_MASK) as usize;
    if shard_id >= shared.shards.len() || local_id >= lock_shard(shared, shard_id).records.len() {
        return Err(Error::InvalidBlock);
    }
    Ok((shard_id, local_id))
}

fn encode_block_id(shard_id: usize, local_id: usize) -> BlockId {
    ((shard_id as u32) << (32 - SHARD_BITS)) | local_id as u32
}

fn route_shard(shared: &SharedEngine, tokens: &[u32]) -> usize {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for token in tokens.iter().take(shared.block_tokens) {
        hash ^= u64::from(*token);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash as usize) % shared.shards.len()
}

fn next_access(shared: &SharedEngine) -> u64 {
    // relaxed ordering is enough because the clock supplies ordering labels; shard mutexes publish block state.
    shared.counters.clock.fetch_add(1, Ordering::Relaxed)
}

fn allocate_local(shared: &SharedEngine, worker: &IoWorker, shard_id: usize) -> Result<BlockId> {
    let mut shard = lock_shard(shared, shard_id);
    if shard.free_logical.is_empty() {
        return Err(Error::OutOfMemory);
    }
    let slot = match shard.slab.alloc_block() {
        Ok(slot) => slot,
        Err(Error::OutOfMemory) => {
            evict_lru_async(shared, worker, &mut shard, shard_id)?;
            shard.slab.alloc_block()?
        }
        Err(error) => return Err(error),
    };
    let local_id = shard.free_logical.pop().ok_or(Error::OutOfMemory)? as usize;
    let access = next_access(shared);
    // safety: the slab pointer names a live slot and `block_bytes` is within that slot.
    unsafe {
        ptr::write_bytes(shard.slab.block_ptr(slot)?, 0, shared.block_bytes);
    }
    shard.records[local_id] = BlockRecord {
        valid: true,
        residence: Residence::Ram(slot),
        pin_count: 0,
        ref_count: 0,
        last_access: access,
        content_hash: 0,
    };
    shard.slab.set_access_and_hash(slot, access, 0)?;
    Ok(encode_block_id(shard_id, local_id))
}

fn evict_lru_async(
    shared: &SharedEngine,
    worker: &IoWorker,
    shard: &mut Shard,
    shard_id: usize,
) -> Result<()> {
    let local_id = shard
        .records
        .iter()
        .enumerate()
        .filter_map(|(index, record)| match record.residence {
            Residence::Ram(_) if record.valid && record.pin_count == 0 => {
                Some((index, record.last_access))
            }
            _ => None,
        })
        .min_by_key(|(_, last_access)| *last_access)
        .map(|(index, _)| index)
        .ok_or(Error::OutOfMemory)?;
    let slot = resident_slot(&shard.records[local_id])?;
    let pointer = shard.slab.block_ptr(slot)?;
    // safety: the selected slot is live and the shard lock keeps its allocation stable until the
    // payload is copied.
    let payload = unsafe { slice::from_raw_parts(pointer, shared.block_bytes) }.to_vec();
    let block_id = encode_block_id(shard_id, local_id);
    let content_hash = shard.records[local_id].content_hash;

    if shared.background_spill {
        let job = IoJob::SpillBlock(SpillBlock {
            shard_id: shard_id as u32,
            block_id,
            content_hash,
            payload,
        });
        match worker.try_submit(job) {
            Ok(completion) => shard.records[local_id].residence = Residence::Spilling(completion),
            Err(IoJob::SpillBlock(job)) => {
                spill_payload_sync(shared, shard, shard_id, local_id, job.payload, content_hash)?;
            }
            Err(IoJob::PrefetchBlock(_)) => {
                return Err(Error::InvalidState("unexpected prefetch queue fallback"));
            }
        }
    } else {
        spill_payload_sync(shared, shard, shard_id, local_id, payload, content_hash)?;
    }
    shard.slab.release(slot)?;
    Ok(())
}

fn spill_payload_sync(
    shared: &SharedEngine,
    shard: &mut Shard,
    shard_id: usize,
    local_id: usize,
    payload: Vec<u8>,
    content_hash: u64,
) -> Result<()> {
    let block_id = u64::from(encode_block_id(shard_id, local_id));
    let location = shard
        .segment
        .append_block(block_id, content_hash, &payload)?;
    shard.records[local_id].residence = Residence::Disk(location);
    shared.counters.disk_spills.fetch_add(1, Ordering::Relaxed);
    shared
        .counters
        .raw_bytes
        .fetch_add(u64::from(location.raw_len), Ordering::Relaxed);
    shared
        .counters
        .stored_bytes
        .fetch_add(u64::from(location.stored_len), Ordering::Relaxed);
    Ok(())
}

fn spill_sync(
    shared: &SharedEngine,
    shard: &mut Shard,
    shard_id: usize,
    local_id: usize,
) -> Result<()> {
    let slot = resident_slot(&shard.records[local_id])?;
    let pointer = shard.slab.block_ptr(slot)?;
    // safety: the selected slot is live and the shard lock keeps its allocation stable until the
    // payload is copied.
    let payload = unsafe { slice::from_raw_parts(pointer, shared.block_bytes) }.to_vec();
    let content_hash = shard.records[local_id].content_hash;
    let block_id = encode_block_id(shard_id, local_id);
    let location = shard
        .segment
        .append_block(u64::from(block_id), content_hash, &payload)?;
    shard.slab.release(slot)?;
    shard.records[local_id].residence = Residence::Disk(location);
    record_spill(shared, location);
    Ok(())
}

fn record_spill(shared: &SharedEngine, location: DiskLocation) {
    shared.counters.disk_spills.fetch_add(1, Ordering::Relaxed);
    shared
        .counters
        .raw_bytes
        .fetch_add(u64::from(location.raw_len), Ordering::Relaxed);
    shared
        .counters
        .stored_bytes
        .fetch_add(u64::from(location.stored_len), Ordering::Relaxed);
}

fn ensure_resident_locked(
    shared: &SharedEngine,
    shard: &mut Shard,
    shard_id: usize,
    local_id: usize,
) -> Result<()> {
    let location = match shard.records[local_id].residence {
        Residence::Ram(_) => return Ok(()),
        Residence::Disk(location) => location,
        Residence::Spilling(_) | Residence::Prefetching(_, _) => {
            return Err(Error::InvalidState("block promotion is already pending"));
        }
        Residence::Failed => return Err(Error::InvalidState("block spill failed")),
        Residence::Free => return Err(Error::InvalidBlock),
    };
    let payload = shard.segment.read_block(location)?;
    let slot = match shard.slab.alloc_block() {
        Ok(slot) => slot,
        Err(Error::OutOfMemory) => {
            let candidate = shard
                .records
                .iter()
                .enumerate()
                .filter_map(|(index, record)| match record.residence {
                    Residence::Ram(_) if record.valid && record.pin_count == 0 => {
                        Some((index, record.last_access))
                    }
                    _ => None,
                })
                .min_by_key(|(_, last_access)| *last_access)
                .map(|(index, _)| index)
                .ok_or(Error::OutOfMemory)?;
            spill_sync(shared, shard, shard_id, candidate)?;
            shard.slab.alloc_block()?
        }
        Err(error) => return Err(error),
    };
    write_slot(&shard.slab, slot, shared.block_bytes, &payload)?;
    let access = next_access(shared);
    let record = &mut shard.records[local_id];
    record.residence = Residence::Ram(slot);
    record.last_access = access;
    shard
        .slab
        .set_access_and_hash(slot, access, record.content_hash)?;
    shared.counters.disk_reloads.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

fn write_slot(slab: &Slab, slot: u32, block_bytes: usize, bytes: &[u8]) -> Result<()> {
    if bytes.len() > block_bytes {
        return Err(Error::CorruptData("restored block exceeds slab block size"));
    }
    let pointer = slab.block_ptr(slot)?;
    // safety: `slot` is a live slab allocation and the caller checked that the input fits the slot.
    unsafe {
        ptr::write_bytes(pointer, 0, block_bytes);
        ptr::copy_nonoverlapping(bytes.as_ptr(), pointer, bytes.len());
    }
    Ok(())
}

fn resident_slot(record: &BlockRecord) -> Result<u32> {
    match record.residence {
        Residence::Ram(slot) => Ok(slot),
        _ => Err(Error::InvalidState("block is not resident in ram")),
    }
}

fn increment_reference(shared: &SharedEngine, block_id: BlockId) -> Result<()> {
    let (shard_id, local_id) = decode_block_id(shared, block_id)?;
    let mut shard = lock_shard(shared, shard_id);
    let record = shard
        .records
        .get_mut(local_id)
        .filter(|record| record.valid)
        .ok_or(Error::InvalidBlock)?;
    record.ref_count = record
        .ref_count
        .checked_add(1)
        .ok_or(Error::InvalidState("reference count overflow"))?;
    Ok(())
}

fn decrement_reference(shared: &SharedEngine, block_id: BlockId) -> Result<()> {
    let (shard_id, local_id) = decode_block_id(shared, block_id)?;
    let mut shard = lock_shard(shared, shard_id);
    let record = shard
        .records
        .get_mut(local_id)
        .filter(|record| record.valid)
        .ok_or(Error::InvalidBlock)?;
    if record.ref_count == 0 {
        return Err(Error::InvalidState("block has no reference to release"));
    }
    record.ref_count -= 1;
    Ok(())
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn process_io_job(shared: &SharedEngine, job: IoJob) -> Result<()> {
    match job {
        IoJob::SpillBlock(job) => process_spill(shared, job),
        IoJob::PrefetchBlock(job) => process_prefetch(shared, job),
    }
}

fn process_spill(shared: &SharedEngine, job: SpillBlock) -> Result<()> {
    let shard_id = job.shard_id as usize;
    if shard_id >= shared.shards.len() {
        return Err(Error::InvalidBlock);
    }
    let local_id = (job.block_id & LOCAL_ID_MASK) as usize;
    let mut shard = lock_shard(shared, shard_id);
    if local_id >= shard.records.len()
        || !matches!(shard.records[local_id].residence, Residence::Spilling(_))
    {
        return Err(Error::InvalidState("spill job no longer owns its block"));
    }
    match shard
        .segment
        .append_block(u64::from(job.block_id), job.content_hash, &job.payload)
    {
        Ok(location) => {
            shard.records[local_id].residence = Residence::Disk(location);
            record_spill(shared, location);
            Ok(())
        }
        Err(error) => {
            shard.records[local_id].residence = Residence::Failed;
            Err(error)
        }
    }
}

fn process_prefetch(shared: &SharedEngine, job: PrefetchBlock) -> Result<()> {
    let shard_id = job.shard_id as usize;
    if shard_id >= shared.shards.len() {
        return Err(Error::InvalidBlock);
    }
    let local_id = (job.block_id & LOCAL_ID_MASK) as usize;
    let mut shard = lock_shard(shared, shard_id);
    if local_id >= shard.records.len()
        || !matches!(
            shard.records[local_id].residence,
            Residence::Prefetching(location, _) if location == job.disk_loc
        )
    {
        return Err(Error::InvalidState("prefetch job no longer owns its block"));
    }
    let payload = match shard.segment.read_block(job.disk_loc) {
        Ok(payload) => payload,
        Err(error) => {
            shard.records[local_id].residence = Residence::Disk(job.disk_loc);
            return Err(error);
        }
    };
    let slot = match shard.slab.alloc_block() {
        Ok(slot) => slot,
        Err(Error::OutOfMemory) => {
            let candidate = shard
                .records
                .iter()
                .enumerate()
                .filter_map(|(index, record)| match record.residence {
                    Residence::Ram(_) if record.valid && record.pin_count == 0 => {
                        Some((index, record.last_access))
                    }
                    _ => None,
                })
                .min_by_key(|(_, last_access)| *last_access)
                .map(|(index, _)| index);
            let Some(candidate) = candidate else {
                shard.records[local_id].residence = Residence::Disk(job.disk_loc);
                return Err(Error::OutOfMemory);
            };
            if let Err(error) = spill_sync(shared, &mut shard, shard_id, candidate) {
                shard.records[local_id].residence = Residence::Disk(job.disk_loc);
                return Err(error);
            }
            match shard.slab.alloc_block() {
                Ok(slot) => slot,
                Err(error) => {
                    shard.records[local_id].residence = Residence::Disk(job.disk_loc);
                    return Err(error);
                }
            }
        }
        Err(error) => {
            shard.records[local_id].residence = Residence::Disk(job.disk_loc);
            return Err(error);
        }
    };
    if let Err(error) = write_slot(&shard.slab, slot, shared.block_bytes, &payload) {
        let _ = shard.slab.release(slot);
        shard.records[local_id].residence = Residence::Disk(job.disk_loc);
        return Err(error);
    }
    let access = next_access(shared);
    let content_hash = shard.records[local_id].content_hash;
    shard.records[local_id].residence = Residence::Ram(slot);
    shard.records[local_id].last_access = access;
    shard.slab.set_access_and_hash(slot, access, content_hash)?;
    shared.counters.disk_reloads.fetch_add(1, Ordering::Relaxed);
    shared
        .counters
        .prefetch_hits
        .fetch_add(1, Ordering::Relaxed);
    Ok(())
}
