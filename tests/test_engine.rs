use kvpage::engine::{EngineConfig, KvEngine};
use kvpage::io_worker::RingQueue;
use kvpage::slab::Slab;
use kvpage::{Error, Result};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "kvpage_engine_{label}_{}_{}",
        std::process::id(),
        nonce
    ))
}

fn config(dir: PathBuf, num_shards: usize, blocks_per_shard: usize) -> EngineConfig {
    EngineConfig {
        num_shards,
        blocks_per_shard,
        max_logical_blocks_per_shard: blocks_per_shard * 8,
        block_bytes: 64,
        block_tokens: 2,
        spill_dir: dir,
        max_segment_bytes: 4096,
        io_queue_capacity: 64,
        background_spill: true,
    }
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if condition() {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
    assert!(condition());
}

#[test]
fn ring_queue_is_bounded_and_preserves_fifo_order_across_wraps() {
    let queue = RingQueue::new(2).unwrap();
    queue.try_push(10).unwrap();
    queue.try_push(20).unwrap();
    assert_eq!(queue.try_push(30), Err(30));
    assert_eq!(queue.try_pop(), Some(10));
    queue.try_push(30).unwrap();
    assert_eq!(queue.try_pop(), Some(20));
    assert_eq!(queue.try_pop(), Some(30));
    assert!(queue.is_empty());
}

#[test]
fn slab_keeps_each_block_start_64_byte_aligned() {
    let slab = Slab::new(65, 3).unwrap();
    let first = slab.alloc_block().unwrap();
    let second = slab.alloc_block().unwrap();
    let third = slab.alloc_block().unwrap();
    let pointers = [
        slab.block_ptr(first).unwrap() as usize,
        slab.block_ptr(second).unwrap() as usize,
        slab.block_ptr(third).unwrap() as usize,
    ];

    assert!(pointers.iter().all(|pointer| pointer % 64 == 0));
    assert_eq!(pointers[1] - pointers[0], 128);
    assert_eq!(pointers[2] - pointers[1], 128);
}

#[test]
fn concurrent_sessions_share_prefixes_and_fork_without_races() -> Result<()> {
    let dir = temp_dir("concurrent");
    let engine = Arc::new(KvEngine::new(config(dir.clone(), 4, 128))?);
    let shared = engine.alloc_block()?;
    engine.write_block(shared, &[0x5a; 64])?;

    let workers = 16;
    let barrier = Arc::new(Barrier::new(workers));
    let mut threads = Vec::new();
    for session in 0..workers {
        let engine = Arc::clone(&engine);
        let barrier = Arc::clone(&barrier);
        threads.push(thread::spawn(move || -> Result<()> {
            let tail = engine.alloc_block()?;
            engine.write_block(tail, &[session as u8; 64])?;
            let tokens = [1, 2, 100 + session as u32, 200 + session as u32];
            engine.insert_prefix(&tokens, &[shared, tail])?;
            barrier.wait();

            engine.fork_block(shared)?;
            let matched = engine.match_prefix(&tokens)?;
            assert_eq!(matched.matched_tokens, tokens.len());
            assert_eq!(matched.block_ids().len(), 2);
            for &block_id in matched.block_ids() {
                engine.unpin_block(block_id)?;
            }
            Ok(())
        }));
    }
    for thread in threads {
        thread.join().unwrap()?;
    }
    let stats = engine.stats();
    assert_eq!(stats.hits, workers as u64);
    assert_eq!(stats.cow_forks, (workers - 1) as u64);
    assert_eq!(stats.misses, 0);

    drop(engine);
    fs::remove_dir_all(dir).unwrap();
    Ok(())
}

#[test]
fn tight_ram_spills_lru_blocks_and_reloads_them_bit_identically() -> Result<()> {
    let dir = temp_dir("eviction");
    let mut settings = config(dir.clone(), 1, 2);
    settings.background_spill = false;
    let engine = KvEngine::new(settings)?;
    let old = engine.alloc_block()?;
    let recent = engine.alloc_block()?;
    let old_bytes = [0x31; 64];
    engine.write_block(old, &old_bytes)?;
    engine.write_block(recent, &[0x72; 64])?;
    engine.insert_prefix(&[11, 12], &[old])?;

    let replacement = engine.alloc_block()?;
    engine.write_block(replacement, &[0x99; 64])?;
    assert_eq!(engine.stats().disk_spills, 1);
    assert!(engine.stats().active_disk_bytes > 0);
    assert!(engine.stats().active_disk_bytes <= 64);

    let matched = engine.match_prefix(&[11, 12])?;
    assert_eq!(matched.block_ids(), &[old]);
    assert_eq!(engine.read_block(old)?, old_bytes);
    for &block_id in matched.block_ids() {
        engine.unpin_block(block_id)?;
    }
    assert_eq!(engine.stats().disk_reloads, 1);
    drop(engine);
    fs::remove_dir_all(dir).unwrap();
    Ok(())
}

#[test]
fn pinned_capacity_returns_oom_without_losing_blocks() -> Result<()> {
    let dir = temp_dir("pinned");
    let engine = KvEngine::new(config(dir.clone(), 1, 2))?;
    let first = engine.alloc_block()?;
    let second = engine.alloc_block()?;
    engine.write_block(first, &[0x12; 64])?;
    engine.write_block(second, &[0x34; 64])?;
    engine.pin_block(first)?;
    engine.pin_block(second)?;

    assert_eq!(engine.alloc_block(), Err(Error::OutOfMemory));

    engine.unpin_block(first)?;
    let third = engine.alloc_block()?;
    assert_ne!(third, first);
    assert_eq!(engine.read_block(second)?, [0x34; 64]);
    drop(engine);
    fs::remove_dir_all(dir).unwrap();
    Ok(())
}

#[test]
fn background_spill_and_prefetch_promote_a_disk_block_before_match() -> Result<()> {
    let dir = temp_dir("prefetch");
    let engine = KvEngine::new(config(dir.clone(), 1, 1))?;
    let cached = engine.alloc_block()?;
    let expected = [0xa7; 64];
    engine.write_block(cached, &expected)?;
    engine.insert_prefix(&[21, 22], &[cached])?;
    let replacement = engine.alloc_block()?;
    engine.write_block(replacement, &[0x18; 64])?;

    wait_until(|| engine.stats().disk_spills == 1);
    assert_eq!(engine.prefetch_prefix(&[21, 22])?, 1);
    wait_until(|| engine.stats().prefetch_hits == 1);
    assert_eq!(engine.stats().disk_reloads, 1);
    assert_eq!(engine.stats().active_ram_bytes, 64);

    let matched = engine.match_prefix(&[21, 22])?;
    assert_eq!(matched.block_ids(), &[cached]);
    assert_eq!(engine.read_block(cached)?, expected);
    for &block_id in matched.block_ids() {
        engine.unpin_block(block_id)?;
    }
    drop(engine);
    fs::remove_dir_all(dir).unwrap();
    Ok(())
}
