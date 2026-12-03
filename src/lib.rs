pub mod compress;
pub mod crc32;
pub mod engine;
pub mod error;
pub mod io_worker;
pub mod protocol;
pub mod radix;
pub mod segment;
pub mod slab;

pub use error::{Error, Result};
pub type KvError = Error;

use engine::{EngineConfig, KvEngine};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr;
use std::slice;

const FFI_OK: i32 = 0;
const FFI_ERROR: i32 = -1;
const FFI_PANIC: i32 = -127;
const FFI_MAX_ITEMS: usize = 1 << 20;

#[allow(non_camel_case_types)]
pub struct kvpage_engine_t {
    engine: KvEngine,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[allow(non_camel_case_types)]
pub struct kvpage_stats_t {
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

/// creates an engine whose backing files live under `data_dir`.
///
/// # safety
///
/// `data_dir` must point to a readable, nul-terminated c string.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_engine_create(
    num_shards: usize,
    blocks_per_shard: usize,
    block_bytes: usize,
    block_tokens: usize,
    data_dir: *const c_char,
) -> *mut kvpage_engine_t {
    match catch_unwind(AssertUnwindSafe(|| {
        if data_dir.is_null() || blocks_per_shard > FFI_MAX_ITEMS {
            return ptr::null_mut();
        }
        // safety: the caller's contract guarantees a readable nul-terminated string, and null
        // was rejected above.
        let directory = unsafe { CStr::from_ptr(data_dir) };
        let Ok(directory) = directory.to_str() else {
            return ptr::null_mut();
        };
        let Some(max_logical_blocks_per_shard) = blocks_per_shard.checked_mul(8) else {
            return ptr::null_mut();
        };
        let config = EngineConfig {
            num_shards,
            blocks_per_shard,
            max_logical_blocks_per_shard,
            block_bytes,
            block_tokens,
            spill_dir: PathBuf::from(directory),
            max_segment_bytes: 64 * 1024 * 1024,
            io_queue_capacity: 256,
            background_spill: true,
        };
        match KvEngine::new(config) {
            Ok(engine) => Box::into_raw(Box::new(kvpage_engine_t { engine })),
            Err(_) => ptr::null_mut(),
        }
    })) {
        Ok(engine) => engine,
        Err(_) => ptr::null_mut(),
    }
}

/// destroys an engine and joins its background worker.
///
/// # safety
///
/// `engine` must be null or a live pointer returned by `kvpage_engine_create`.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_engine_destroy(engine: *mut kvpage_engine_t) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            // safety: the caller guarantees that a non-null handle is live and uniquely destroyed.
            unsafe {
                drop(Box::from_raw(engine));
            }
        }
    }));
}

/// allocates a logical block, using `shard_hint` to select its memory shard.
///
/// # safety
///
/// `engine` must be live and `out_block_id` must point to writable storage.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_alloc_block(
    engine: *mut kvpage_engine_t,
    shard_hint: u32,
    out_block_id: *mut u32,
) -> i32 {
    ffi_status(|| {
        if engine.is_null() || out_block_id.is_null() {
            return Err(Error::InvalidInput("null ffi pointer"));
        }
        // safety: both pointers are non-null, and the caller guarantees a live engine and writable
        // output storage.
        let engine = unsafe { &(*engine).engine };
        let block_id = engine.alloc_block_on_shard(shard_hint as usize)?;
        // safety: `out_block_id` is non-null and writable under the caller's ffi contract.
        unsafe {
            *out_block_id = block_id;
        }
        Ok(())
    })
}

/// returns the direct slab pointer only while the block has an active pin.
///
/// # safety
///
/// `engine` must be live and `out_len` must point to writable storage. the caller
/// must keep the block pinned until it stops using the returned pointer.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_block_ptr(
    engine: *mut kvpage_engine_t,
    block_id: u32,
    out_len: *mut usize,
) -> *mut u8 {
    match catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || out_len.is_null() {
            return ptr::null_mut();
        }
        // safety: `out_len` is non-null and writable under the caller's ffi contract.
        unsafe {
            *out_len = 0;
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        let engine = unsafe { &(*engine).engine };
        match engine.block_ptr_if_pinned(block_id) {
            Ok(pointer) => {
                // safety: `out_len` remains writable under the caller's ffi contract.
                unsafe {
                    *out_len = engine.block_bytes();
                }
                pointer
            }
            Err(_) => ptr::null_mut(),
        }
    })) {
        Ok(pointer) => pointer,
        Err(_) => ptr::null_mut(),
    }
}

/// inserts token and block arrays as one prefix route.
///
/// # safety
///
/// `engine` must be live; each nonempty input array must point to readable
/// storage for its declared number of elements.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_insert_prefix(
    engine: *mut kvpage_engine_t,
    tokens: *const u32,
    tokens_len: usize,
    block_ids: *const u32,
    block_count: usize,
) -> i32 {
    ffi_status(|| {
        if engine.is_null()
            || tokens_len == 0
            || tokens_len > FFI_MAX_ITEMS
            || block_count > FFI_MAX_ITEMS
            || tokens.is_null()
            || (block_count != 0 && block_ids.is_null())
        {
            return Err(Error::InvalidInput("invalid ffi array"));
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        let engine = unsafe { &(*engine).engine };
        // safety: the pointer is non-null, the length is nonzero and bounded, and the caller
        // guarantees readable storage for that many tokens.
        let tokens = unsafe { slice::from_raw_parts(tokens, tokens_len) };
        let block_ids = if block_count == 0 {
            &[]
        } else {
            // safety: the pointer is non-null and the caller guarantees readable storage for the
            // bounded declared number of block ids.
            unsafe { slice::from_raw_parts(block_ids, block_count) }
        };
        engine.insert_prefix(tokens, block_ids)
    })
}

/// matches a prefix and pins each returned block until the caller unpins it.
///
/// # safety
///
/// `engine` must be live. inputs and required output pointers must remain valid
/// for the declared lengths; output arrays must have `block_capacity` elements.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_match_prefix(
    engine: *mut kvpage_engine_t,
    tokens: *const u32,
    tokens_len: usize,
    out_blocks: *mut u32,
    block_capacity: usize,
    out_block_count: *mut usize,
    out_matched_tokens: *mut usize,
) -> i32 {
    ffi_status(|| {
        if engine.is_null()
            || out_block_count.is_null()
            || out_matched_tokens.is_null()
            || tokens_len > FFI_MAX_ITEMS
            || block_capacity > FFI_MAX_ITEMS
            || (tokens_len != 0 && tokens.is_null())
        {
            return Err(Error::InvalidInput("invalid ffi pointer or length"));
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        let engine = unsafe { &(*engine).engine };
        let tokens = if tokens_len == 0 {
            &[]
        } else {
            // safety: the pointer is non-null and the caller guarantees readable storage for the
            // bounded declared number of tokens.
            unsafe { slice::from_raw_parts(tokens, tokens_len) }
        };
        let result = engine.match_prefix(tokens)?;
        let block_ids = result.block_ids();
        // safety: both output pointers are non-null and writable under the caller's ffi contract.
        unsafe {
            *out_block_count = block_ids.len();
            *out_matched_tokens = result.matched_tokens;
        }
        if block_ids.len() > block_capacity || (!block_ids.is_empty() && out_blocks.is_null()) {
            for &block_id in block_ids {
                let _ = engine.unpin_block(block_id);
            }
            return Err(Error::InvalidInput("ffi output array is too small"));
        }
        if !block_ids.is_empty() {
            // safety: null was rejected for nonempty output, capacity was checked, and the caller
            // guarantees writable storage for `block_capacity` ids.
            unsafe {
                ptr::copy_nonoverlapping(block_ids.as_ptr(), out_blocks, block_ids.len());
            }
        }
        Ok(())
    })
}

/// queues disk-resident prefix blocks for asynchronous promotion.
///
/// # safety
///
/// `engine` must be live and `tokens` must point to readable storage when its
/// length is nonzero.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_prefetch_prefix(
    engine: *mut kvpage_engine_t,
    tokens: *const u32,
    tokens_len: usize,
) -> i32 {
    ffi_status(|| {
        if engine.is_null() || tokens_len == 0 || tokens_len > FFI_MAX_ITEMS || tokens.is_null() {
            return Err(Error::InvalidInput("invalid ffi token array"));
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        let engine = unsafe { &(*engine).engine };
        // safety: the pointer is non-null and the caller guarantees readable storage for the
        // bounded, nonzero token count.
        let tokens = unsafe { slice::from_raw_parts(tokens, tokens_len) };
        engine.prefetch_prefix(tokens)?;
        Ok(())
    })
}

/// performs a copy-on-write fork when the block has multiple prefix owners.
///
/// # safety
///
/// `engine` must be live and `out_block_id` must point to writable storage.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_fork_block(
    engine: *mut kvpage_engine_t,
    block_id: u32,
    out_block_id: *mut u32,
) -> i32 {
    ffi_status(|| {
        if engine.is_null() || out_block_id.is_null() {
            return Err(Error::InvalidInput("null ffi pointer"));
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        let engine = unsafe { &(*engine).engine };
        let forked = engine.fork_block(block_id)?;
        // safety: `out_block_id` is non-null and writable under the caller's ffi contract.
        unsafe {
            *out_block_id = forked;
        }
        Ok(())
    })
}

/// pins a block so eviction cannot reuse its slab slot.
///
/// # safety
///
/// `engine` must be live.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_pin_block(engine: *mut kvpage_engine_t, block_id: u32) -> i32 {
    ffi_status(|| {
        if engine.is_null() {
            return Err(Error::InvalidInput("null ffi pointer"));
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        unsafe { &(*engine).engine }.pin_block(block_id)
    })
}

/// releases one active pin.
///
/// # safety
///
/// `engine` must be live.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_unpin_block(engine: *mut kvpage_engine_t, block_id: u32) -> i32 {
    ffi_status(|| {
        if engine.is_null() {
            return Err(Error::InvalidInput("null ffi pointer"));
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        unsafe { &(*engine).engine }.unpin_block(block_id)
    })
}

/// copies the current engine counters into a c-compatible structure.
///
/// # safety
///
/// `engine` must be live and `out_stats` must point to writable storage.
#[no_mangle]
#[allow(clippy::missing_safety_doc)]
pub unsafe extern "C" fn kvpage_get_stats(
    engine: *mut kvpage_engine_t,
    out_stats: *mut kvpage_stats_t,
) -> i32 {
    ffi_status(|| {
        if engine.is_null() || out_stats.is_null() {
            return Err(Error::InvalidInput("null ffi pointer"));
        }
        // safety: `engine` is non-null and the caller guarantees it points to a live engine.
        let stats = unsafe { &(*engine).engine }.stats();
        // safety: `out_stats` is non-null and writable under the caller's ffi contract.
        unsafe {
            *out_stats = kvpage_stats_t {
                hits: stats.hits,
                misses: stats.misses,
                cow_forks: stats.cow_forks,
                disk_spills: stats.disk_spills,
                disk_reloads: stats.disk_reloads,
                prefetch_hits: stats.prefetch_hits,
                compression_ratio: stats.compression_ratio,
                active_ram_bytes: stats.active_ram_bytes,
                active_disk_bytes: stats.active_disk_bytes,
            };
        }
        Ok(())
    })
}

fn ffi_status(operation: impl FnOnce() -> Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(())) => FFI_OK,
        Ok(Err(_)) => FFI_ERROR,
        Err(_) => FFI_PANIC,
    }
}
