use kvpage::engine::{EngineConfig, EngineStats, KvEngine};
use kvpage::{Error, Result};
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const BLOCK_TOKENS: usize = 16;
const BLOCK_BYTES: usize = 4096;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Result<Self> {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::InvalidState("system clock predates unix epoch"))?
            .as_nanos();
        Ok(Self(std::env::temp_dir().join(format!(
            "kvpage_bench_{label}_{}_{}",
            std::process::id(),
            nonce
        ))))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if self.0.exists() && fs::remove_dir_all(&self.0).is_err() {
            eprintln!("benchmark cleanup failed");
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("benchmark failed: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    println!("kvpage release workload benchmark");
    println!("scenario | metric | measured value");
    benchmark_chat()?;
    benchmark_rag()?;
    benchmark_spill()?;
    Ok(())
}

fn config(
    dir: PathBuf,
    blocks_per_shard: usize,
    max_logical_blocks_per_shard: usize,
    background_spill: bool,
) -> EngineConfig {
    EngineConfig {
        num_shards: 1,
        blocks_per_shard,
        max_logical_blocks_per_shard,
        block_bytes: BLOCK_BYTES,
        block_tokens: BLOCK_TOKENS,
        spill_dir: dir,
        max_segment_bytes: 1024 * 1024,
        io_queue_capacity: 256,
        background_spill,
    }
}

fn benchmark_chat() -> Result<()> {
    const SESSIONS: usize = 64;
    const SYSTEM_TOKENS: usize = 512;
    const TURN_TOKENS: usize = 128;
    const TURNS: usize = 4;
    let temp_dir = TempDir::new("chat")?;
    let engine = KvEngine::new(config(
        temp_dir.path().to_path_buf(),
        SESSIONS * 32 + 64,
        SESSIONS * 64 * 2,
        false,
    ))?;

    let system: Vec<u32> = (1..=SYSTEM_TOKENS as u32).collect();
    let system_blocks = allocate_blocks(&engine, SYSTEM_TOKENS / BLOCK_TOKENS, 7)?;
    engine.insert_prefix(&system, &system_blocks)?;

    let mut matched_tokens = 0_u64;
    let mut requested_tokens = 0_u64;
    let mut latencies = Vec::with_capacity(SESSIONS);
    for session in 0..SESSIONS {
        let turn_tokens = TURN_TOKENS * TURNS;
        let mut tokens = system.clone();
        tokens.extend(
            (0..turn_tokens)
                .map(|offset| 100_000 + session as u32 * turn_tokens as u32 + offset as u32),
        );

        let started = Instant::now();
        let matched = engine.match_prefix(&tokens)?;
        if matched.matched_tokens != SYSTEM_TOKENS {
            return Err(Error::InvalidState(
                "chat trace missed its shared system prompt",
            ));
        }
        latencies.push(started.elapsed().as_nanos());
        matched_tokens += matched.matched_tokens as u64;
        requested_tokens += tokens.len() as u64;
        for &block_id in matched.block_ids() {
            engine.unpin_block(block_id)?;
        }

        let tail_blocks =
            allocate_blocks(&engine, turn_tokens / BLOCK_TOKENS, 100 + session as u64)?;
        let mut block_ids = system_blocks.clone();
        block_ids.extend(tail_blocks);
        engine.insert_prefix(&tokens, &block_ids)?;
    }

    let logical_blocks = SESSIONS * (SYSTEM_TOKENS + TURN_TOKENS * TURNS) / BLOCK_TOKENS;
    let physical_blocks = system_blocks.len() + SESSIONS * TURN_TOKENS * TURNS / BLOCK_TOKENS;
    let saved_bytes = (logical_blocks - physical_blocks) * BLOCK_BYTES;
    println!(
        "chat | sessions / shared prompt / turns | {SESSIONS} / {SYSTEM_TOKENS} tokens / {TURNS} x {TURN_TOKENS} tokens"
    );
    println!(
        "chat | prefix cache hit rate | {:.2}% ({matched_tokens}/{requested_tokens} matched tokens)",
        percent(matched_tokens, requested_tokens)
    );
    println!(
        "chat | ram saved through shared-prefix ownership | {:.2} mb ({:.2}%)",
        saved_bytes as f64 / (1024.0 * 1024.0),
        percent(
            logical_blocks as u64 - physical_blocks as u64,
            logical_blocks as u64
        )
    );
    print_latency("chat", "match_prefix", &latencies, "ns");
    Ok(())
}

fn benchmark_rag() -> Result<()> {
    const CHUNKS: usize = 8;
    const SESSIONS_PER_CHUNK: usize = 4;
    const CONTEXT_TOKENS: usize = 2048;
    const USER_TOKENS: usize = 128;
    let sessions = CHUNKS * SESSIONS_PER_CHUNK;
    let context_blocks = CONTEXT_TOKENS / BLOCK_TOKENS;
    let temp_dir = TempDir::new("rag")?;
    let physical_blocks = CHUNKS * context_blocks + CHUNKS + sessions * USER_TOKENS / BLOCK_TOKENS;
    let engine = KvEngine::new(config(
        temp_dir.path().to_path_buf(),
        physical_blocks + sessions + 8,
        physical_blocks * 2,
        false,
    ))?;

    let mut contexts = Vec::with_capacity(CHUNKS);
    let mut context_block_ids = Vec::with_capacity(CHUNKS);
    let mut branch_tokens = Vec::with_capacity(CHUNKS);
    let mut branch_blocks = Vec::with_capacity(CHUNKS);
    for chunk in 0..CHUNKS {
        let context: Vec<u32> = (0..CONTEXT_TOKENS)
            .map(|offset| 10_000 + chunk as u32 * 10_000 + offset as u32)
            .collect();
        let blocks = allocate_blocks(&engine, context_blocks, 1_000 + chunk as u64)?;
        engine.insert_prefix(&context, &blocks)?;

        let branch: Vec<u32> = (0..BLOCK_TOKENS)
            .map(|offset| 500_000 + chunk as u32 * 100 + offset as u32)
            .collect();
        let branch_block = allocate_blocks(&engine, 1, 2_000 + chunk as u64)?[0];
        let mut base_tokens = context.clone();
        base_tokens.extend_from_slice(&branch);
        let mut base_blocks = blocks.clone();
        base_blocks.push(branch_block);
        engine.insert_prefix(&base_tokens, &base_blocks)?;

        contexts.push(context);
        context_block_ids.push(blocks);
        branch_tokens.push(branch);
        branch_blocks.push(branch_block);
    }

    let mut cached_tokens = 0_u64;
    let mut requested_tokens = 0_u64;
    let mut match_latencies = Vec::with_capacity(sessions);
    for session in 0..sessions {
        let chunk = session / SESSIONS_PER_CHUNK;
        let user: Vec<u32> = (0..USER_TOKENS)
            .map(|offset| 700_000 + session as u32 * USER_TOKENS as u32 + offset as u32)
            .collect();
        let mut tokens = contexts[chunk].clone();
        tokens.extend_from_slice(&branch_tokens[chunk]);
        tokens.extend_from_slice(&user);

        let started = Instant::now();
        let matched = engine.match_prefix(&tokens)?;
        if matched.matched_tokens != CONTEXT_TOKENS + BLOCK_TOKENS {
            return Err(Error::InvalidState("rag trace missed its shared context"));
        }
        match_latencies.push(started.elapsed().as_nanos());
        cached_tokens += matched.matched_tokens as u64;
        requested_tokens += tokens.len() as u64;
        for &block_id in matched.block_ids() {
            engine.unpin_block(block_id)?;
        }

        let tail = allocate_blocks(&engine, USER_TOKENS / BLOCK_TOKENS, 3_000 + session as u64)?;
        let mut route_blocks = context_block_ids[chunk].clone();
        route_blocks.push(branch_blocks[chunk]);
        route_blocks.extend(tail);
        engine.insert_prefix(&tokens, &route_blocks)?;
        let forked = engine.fork_block(branch_blocks[chunk])?;
        engine.write_block(forked, &block_payload(4_000 + session as u64))?;
    }
    let match_elapsed = match_latencies.iter().sum::<u128>() as f64 / 1_000_000_000.0;
    let stats: EngineStats = engine.stats();
    println!(
        "rag | sessions / shared chunks / chunk size | {sessions} / {CHUNKS} / {CONTEXT_TOKENS} tokens"
    );
    println!(
        "rag | prefix reuse | {:.2}% ({cached_tokens}/{requested_tokens} matched tokens)",
        percent(cached_tokens, requested_tokens)
    );
    println!(
        "rag | copy-on-write forks | {} / {sessions} ({:.2}%)",
        stats.cow_forks,
        percent(stats.cow_forks, sessions as u64)
    );
    println!(
        "rag | cached-token throughput | {:.0} tokens/sec",
        cached_tokens as f64 / match_elapsed.max(f64::MIN_POSITIVE)
    );
    print_latency("rag", "match_prefix", &match_latencies, "ns");
    Ok(())
}

fn benchmark_spill() -> Result<()> {
    const WORKING_SET: usize = 32;
    const RAM_BLOCKS: usize = WORKING_SET / 4;
    let temp_dir = TempDir::new("spill")?;
    let engine = KvEngine::new(config(
        temp_dir.path().to_path_buf(),
        RAM_BLOCKS,
        WORKING_SET * 2,
        false,
    ))?;
    let token_chunks: Vec<Vec<u32>> = (0..WORKING_SET)
        .map(|index| {
            (0..BLOCK_TOKENS)
                .map(|offset| 1_000_000 + index as u32 * 32 + offset as u32)
                .collect()
        })
        .collect();
    let mut spill_latencies = Vec::new();
    for (index, tokens) in token_chunks.iter().enumerate() {
        let spills_before = engine.stats().disk_spills;
        let started = Instant::now();
        let block_id = engine.alloc_block()?;
        if engine.stats().disk_spills > spills_before {
            spill_latencies.push(started.elapsed().as_nanos());
        }
        engine.write_block(block_id, &block_payload(10_000 + index as u64))?;
        engine.insert_prefix(tokens, &[block_id])?;
    }

    let mut prefetch_submitted = 0_u64;
    let mut reload_latencies = Vec::new();
    let mut match_latencies = Vec::with_capacity(WORKING_SET);
    for (index, tokens) in token_chunks.iter().enumerate() {
        let mut prefetched = false;
        if index % 2 == 0 {
            let before = engine.stats().prefetch_hits;
            let started = Instant::now();
            let queued = engine.prefetch_prefix(tokens)?;
            prefetch_submitted += queued as u64;
            if queued != 0 {
                wait_for_prefetch(&engine, before + queued as u64)?;
                reload_latencies.push(started.elapsed().as_nanos());
                prefetched = true;
            }
        }

        let reloads_before = engine.stats().disk_reloads;
        let started = Instant::now();
        let matched = engine.match_prefix(tokens)?;
        let elapsed = started.elapsed().as_nanos();
        match_latencies.push(elapsed);
        if !prefetched && engine.stats().disk_reloads > reloads_before {
            reload_latencies.push(elapsed);
        }
        for &block_id in matched.block_ids() {
            engine.unpin_block(block_id)?;
        }
    }

    let stats = engine.stats();
    let prefetch_rate = if prefetch_submitted == 0 {
        0.0
    } else {
        percent(stats.prefetch_hits, prefetch_submitted)
    };
    let raw_per_stored = if stats.compression_ratio <= 0.0 {
        1.0
    } else {
        1.0 / stats.compression_ratio
    };
    println!(
        "spill | working set / ram capacity | {WORKING_SET} blocks / {RAM_BLOCKS} blocks (25%)"
    );
    println!(
        "spill | disk spills / disk reloads | {} / {}",
        stats.disk_spills, stats.disk_reloads
    );
    println!(
        "spill | compression ratio (raw / stored) | {:.2}x",
        raw_per_stored
    );
    println!("spill | prefetch hit rate | {prefetch_rate:.2}%");
    print_latency("spill", "disk spill", &spill_latencies, "us");
    print_latency("spill", "disk reload", &reload_latencies, "us");
    print_latency("spill", "match_prefix", &match_latencies, "ns");
    Ok(())
}

fn allocate_blocks(engine: &KvEngine, count: usize, seed: u64) -> Result<Vec<u32>> {
    let mut blocks = Vec::with_capacity(count);
    for index in 0..count {
        let block_id = engine.alloc_block()?;
        engine.write_block(block_id, &block_payload(seed.wrapping_add(index as u64)))?;
        blocks.push(block_id);
    }
    Ok(blocks)
}

fn block_payload(seed: u64) -> Vec<u8> {
    (0..BLOCK_BYTES)
        .map(|index| ((index / 64 + seed as usize) % 7) as u8)
        .collect()
}

fn wait_for_prefetch(engine: &KvEngine, target: u64) -> Result<()> {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if engine.stats().prefetch_hits >= target {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(1));
    }
    if engine.stats().prefetch_hits >= target {
        Ok(())
    } else {
        Err(Error::InvalidState("prefetch completion timed out"))
    }
}

fn percent(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 * 100.0 / denominator as f64
    }
}

fn print_latency(scenario: &str, metric: &str, samples: &[u128], unit: &str) {
    if samples.is_empty() {
        println!("{scenario} | {metric} latency | no samples");
        return;
    }
    let p50 = percentile(samples, 0.50);
    let p95 = percentile(samples, 0.95);
    let p99 = percentile(samples, 0.99);
    if unit == "us" {
        println!(
            "{scenario} | {metric} latency | p50={:.2} us, p95={:.2} us, p99={:.2} us",
            p50 as f64 / 1000.0,
            p95 as f64 / 1000.0,
            p99 as f64 / 1000.0
        );
    } else {
        println!(
            "{scenario} | {metric} latency | p50={p50} ns ({:.3} us), p95={p95} ns ({:.3} us), p99={p99} ns ({:.3} us)",
            p50 as f64 / 1000.0,
            p95 as f64 / 1000.0,
            p99 as f64 / 1000.0
        );
    }
}

fn percentile(samples: &[u128], percentile: f64) -> u128 {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = ((sorted.len() as f64 * percentile).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[index]
}
