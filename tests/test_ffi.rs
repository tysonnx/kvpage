use kvpage::{
    kvpage_alloc_block, kvpage_block_ptr, kvpage_engine_create, kvpage_engine_destroy,
    kvpage_fork_block, kvpage_get_stats, kvpage_insert_prefix, kvpage_match_prefix,
    kvpage_pin_block, kvpage_prefetch_prefix, kvpage_stats_t, kvpage_unpin_block,
};
use std::ffi::CString;
use std::fs;
use std::ptr;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn temp_dir() -> std::path::PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("kvpage_ffi_{}_{}", std::process::id(), nonce))
}

#[test]
fn c_abi_lifecycle_preserves_zero_copy_pointer_and_pin_contract() {
    let dir = temp_dir();
    let path = CString::new(dir.to_str().unwrap()).unwrap();
    // safety: `path` is nul-terminated and remains alive for the create call.
    let engine = unsafe { kvpage_engine_create(1, 8, 64, 2, path.as_ptr()) };
    assert!(!engine.is_null());

    let mut block_id = 0;
    // safety: the engine is live and the output points to writable storage.
    assert_eq!(unsafe { kvpage_alloc_block(engine, 0, &mut block_id) }, 0);
    let mut pointer_len = 0;
    // safety: the engine is live and the output length is writable.
    assert!(unsafe { kvpage_block_ptr(engine, block_id, &mut pointer_len) }.is_null());
    // safety: the engine is live and the output length is writable.
    assert!(unsafe { kvpage_block_ptr(engine, u32::MAX, &mut pointer_len) }.is_null());
    // safety: the engine is live and the block id was returned by allocation.
    assert_eq!(unsafe { kvpage_pin_block(engine, block_id) }, 0);
    // safety: the engine is live, the block is pinned, and the output length is writable.
    let pointer = unsafe { kvpage_block_ptr(engine, block_id, &mut pointer_len) };
    assert!(!pointer.is_null());
    assert_eq!(pointer_len, 64);
    // safety: the returned pointer covers `pointer_len` writable bytes while the block is pinned.
    unsafe {
        std::ptr::write_bytes(pointer, 0x5c, pointer_len);
    }

    let tokens = [41_u32, 42];
    let block_ids = [block_id];
    assert_eq!(
        // safety: both arrays are readable for their declared lengths and the engine is live.
        unsafe {
            kvpage_insert_prefix(
                engine,
                tokens.as_ptr(),
                tokens.len(),
                block_ids.as_ptr(),
                block_ids.len(),
            )
        },
        0
    );
    assert_eq!(
        // safety: both arrays are readable for their declared lengths and the engine is live.
        unsafe {
            kvpage_insert_prefix(
                engine,
                tokens.as_ptr(),
                tokens.len(),
                block_ids.as_ptr(),
                block_ids.len(),
            )
        },
        0
    );

    let mut matched_ids = [0_u32; 2];
    let mut matched_count = 0;
    let mut matched_tokens = 0;
    assert_eq!(
        // safety: the input is readable and every output points to writable storage of sufficient
        // capacity; the engine is live.
        unsafe {
            kvpage_match_prefix(
                engine,
                tokens.as_ptr(),
                tokens.len(),
                matched_ids.as_mut_ptr(),
                matched_ids.len(),
                &mut matched_count,
                &mut matched_tokens,
            )
        },
        0
    );
    assert_eq!(matched_count, 1);
    assert_eq!(matched_tokens, 2);
    assert_eq!(matched_ids[0], block_id);
    // safety: the engine is live and this id was pinned by the successful match.
    assert_eq!(unsafe { kvpage_unpin_block(engine, matched_ids[0]) }, 0);

    let mut forked_id = 0;
    assert_eq!(
        // safety: the engine is live and the output points to writable storage.
        unsafe { kvpage_fork_block(engine, block_id, &mut forked_id) },
        0
    );
    assert_ne!(forked_id, block_id);
    // safety: the engine is live and the original block still has its explicit pin.
    assert_eq!(unsafe { kvpage_unpin_block(engine, block_id) }, 0);

    // safety: the engine is live and the forked id was returned by the fork operation.
    assert_eq!(unsafe { kvpage_pin_block(engine, forked_id) }, 0);
    // safety: the engine is live, the forked block is pinned, and the output length is writable.
    let forked_pointer = unsafe { kvpage_block_ptr(engine, forked_id, &mut pointer_len) };
    assert!(!forked_pointer.is_null());
    // safety: the returned pointer covers `pointer_len` readable bytes while the block is pinned.
    let copied = unsafe { std::slice::from_raw_parts(forked_pointer, pointer_len) };
    assert!(copied.iter().all(|byte| *byte == 0x5c));
    // safety: the engine is live and the forked block has an active pin.
    assert_eq!(unsafe { kvpage_unpin_block(engine, forked_id) }, 0);

    let mut stats = kvpage_stats_t::default();
    // safety: the engine is live and `stats` points to writable storage.
    assert_eq!(unsafe { kvpage_get_stats(engine, &mut stats) }, 0);
    assert_eq!(stats.cow_forks, 1);
    assert!(stats.hits >= 1);
    // safety: the live engine is destroyed once, and the null destroy call is explicitly allowed.
    unsafe {
        kvpage_engine_destroy(engine);
        kvpage_engine_destroy(ptr::null_mut());
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ffi_null_inputs_fail_without_unwinding() {
    let mut block_id = 0;
    let mut output_len = 0;
    let mut stats = kvpage_stats_t::default();
    // safety: a null data directory is explicitly rejected before it is read.
    assert!(unsafe { kvpage_engine_create(1, 1, 64, 2, ptr::null()) }.is_null());
    assert_ne!(
        // safety: a null engine is explicitly rejected before it is dereferenced.
        unsafe { kvpage_alloc_block(ptr::null_mut(), 0, &mut block_id) },
        0
    );
    // safety: a null engine is explicitly rejected before it is dereferenced.
    assert!(unsafe { kvpage_block_ptr(ptr::null_mut(), 0, &mut output_len) }.is_null());
    assert_ne!(
        // safety: the null engine and arrays are rejected before use.
        unsafe { kvpage_insert_prefix(ptr::null_mut(), ptr::null(), 0, ptr::null(), 0) },
        0
    );
    let mut matched_count = 0;
    let mut matched_tokens = 0;
    assert_ne!(
        // safety: the null engine and arrays are rejected before use.
        unsafe {
            kvpage_match_prefix(
                ptr::null_mut(),
                ptr::null(),
                0,
                ptr::null_mut(),
                0,
                &mut matched_count,
                &mut matched_tokens,
            )
        },
        0
    );
    assert_ne!(
        // safety: the null engine and token array are rejected before use.
        unsafe { kvpage_prefetch_prefix(ptr::null_mut(), ptr::null(), 0) },
        0
    );
    assert_ne!(
        // safety: the null engine is explicitly rejected before it is dereferenced.
        unsafe { kvpage_fork_block(ptr::null_mut(), 0, &mut block_id) },
        0
    );
    // safety: the null engine is explicitly rejected before it is dereferenced.
    assert_ne!(unsafe { kvpage_pin_block(ptr::null_mut(), 0) }, 0);
    // safety: the null engine is explicitly rejected before it is dereferenced.
    assert_ne!(unsafe { kvpage_unpin_block(ptr::null_mut(), 0) }, 0);
    // safety: the null engine is rejected and `stats` points to writable storage.
    assert_ne!(unsafe { kvpage_get_stats(ptr::null_mut(), &mut stats) }, 0);
    // safety: null is explicitly accepted by the destroy entrypoint.
    assert_eq!(unsafe { kvpage_engine_destroy(ptr::null_mut()) }, ());
}

#[test]
fn ffi_block_ptr_rejects_disk_evicted_blocks() {
    let dir = temp_dir();
    let path = CString::new(dir.to_str().unwrap()).unwrap();
    // safety: `path` is nul-terminated and remains alive for the create call.
    let engine = unsafe { kvpage_engine_create(1, 1, 64, 2, path.as_ptr()) };
    assert!(!engine.is_null());

    let mut evicted_id = 0;
    // safety: the engine is live and the output points to writable storage.
    assert_eq!(unsafe { kvpage_alloc_block(engine, 0, &mut evicted_id) }, 0);
    // safety: the engine is live and `evicted_id` was returned by allocation.
    assert_eq!(unsafe { kvpage_pin_block(engine, evicted_id) }, 0);
    let mut length = 0;
    // safety: the engine is live, the block is pinned, and the length output is writable.
    let pointer = unsafe { kvpage_block_ptr(engine, evicted_id, &mut length) };
    assert!(!pointer.is_null());
    // safety: the pointer covers `length` writable bytes while the block is pinned.
    unsafe {
        std::ptr::write_bytes(pointer, 0x4a, length);
    }
    // safety: the engine is live and `evicted_id` has an active pin.
    assert_eq!(unsafe { kvpage_unpin_block(engine, evicted_id) }, 0);
    let tokens = [7_u32, 8];
    let block_ids = [evicted_id];
    assert_eq!(
        // safety: both arrays are readable for their declared lengths and the engine is live.
        unsafe {
            kvpage_insert_prefix(
                engine,
                tokens.as_ptr(),
                tokens.len(),
                block_ids.as_ptr(),
                block_ids.len(),
            )
        },
        0
    );

    let mut replacement_id = 0;
    // safety: the engine is live and the output points to writable storage.
    assert_eq!(
        unsafe { kvpage_alloc_block(engine, 0, &mut replacement_id) },
        0
    );
    assert_ne!(replacement_id, evicted_id);

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let mut stats = kvpage_stats_t::default();
        // safety: the engine is live and `stats` points to writable storage.
        assert_eq!(unsafe { kvpage_get_stats(engine, &mut stats) }, 0);
        if stats.disk_spills != 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "background spill did not complete"
        );
        thread::sleep(Duration::from_millis(5));
    }

    // safety: the engine is live and the output length is writable; the spilled block is unpinned.
    assert!(unsafe { kvpage_block_ptr(engine, evicted_id, &mut length) }.is_null());
    // safety: the live engine is destroyed exactly once.
    unsafe {
        kvpage_engine_destroy(engine);
    }
    fs::remove_dir_all(dir).unwrap();
}
