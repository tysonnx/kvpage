use kvpage::engine::{EngineConfig, KvEngine};
use kvpage::protocol::serve_connection;
use std::collections::HashMap;
use std::io::{self, BufRead};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

struct Arguments {
    bind: String,
    data_dir: PathBuf,
    ram_mb: usize,
    shards: usize,
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
}

fn main() {
    match parse_arguments() {
        Ok(Some(arguments)) => {
            if run_server(arguments).is_err() {
                eprintln!("server stopped after an error");
                std::process::exit(1);
            }
        }
        Ok(None) => print_help(),
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    }
}

fn parse_arguments() -> Result<Option<Arguments>, &'static str> {
    let mut arguments = Arguments {
        bind: "127.0.0.1:7420".to_owned(),
        data_dir: PathBuf::from("kvpage-data"),
        ram_mb: 1024,
        shards: 4,
        layers: 32,
        kv_heads: 8,
        head_dim: 128,
    };
    let mut values = std::env::args().skip(1);
    while let Some(flag) = values.next() {
        if flag == "--help" {
            return Ok(None);
        }
        let value = values.next().ok_or("missing value for cli flag")?;
        match flag.as_str() {
            "--bind" => arguments.bind = value,
            "--data-dir" => arguments.data_dir = PathBuf::from(value),
            "--ram-mb" => arguments.ram_mb = value.parse().map_err(|_| "invalid ram size")?,
            "--shards" => arguments.shards = value.parse().map_err(|_| "invalid shard count")?,
            "--layers" => arguments.layers = value.parse().map_err(|_| "invalid layer count")?,
            "--kv-heads" => {
                arguments.kv_heads = value.parse().map_err(|_| "invalid kv head count")?
            }
            "--head-dim" => {
                arguments.head_dim = value.parse().map_err(|_| "invalid head dimension")?
            }
            _ => return Err("unknown cli flag"),
        }
    }
    if arguments.shards == 0
        || arguments.layers == 0
        || arguments.kv_heads == 0
        || arguments.head_dim == 0
        || arguments.ram_mb == 0
    {
        return Err("engine dimensions must be nonzero");
    }
    Ok(Some(arguments))
}

fn print_help() {
    println!("kvpage transfer server");
    println!("usage: kvpage-server [--bind <addr>] [--data-dir <path>]");
    println!("       [--ram-mb <n>] [--shards <n>] [--layers <n>]");
    println!("       [--kv-heads <n>] [--head-dim <n>]");
    println!("type shutdown on stdin to stop cleanly");
}

fn run_server(arguments: Arguments) -> io::Result<()> {
    let block_bytes = 2_usize
        .checked_mul(arguments.layers)
        .and_then(|bytes| bytes.checked_mul(16))
        .and_then(|bytes| bytes.checked_mul(arguments.kv_heads))
        .and_then(|bytes| bytes.checked_mul(arguments.head_dim))
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "block size overflow"))?;
    let ram_bytes = arguments
        .ram_mb
        .checked_mul(1024 * 1024)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "ram size overflow"))?;
    let total_blocks = (ram_bytes / block_bytes).max(arguments.shards);
    let blocks_per_shard = (total_blocks / arguments.shards).max(1);
    let engine = Arc::new(
        KvEngine::new(EngineConfig {
            num_shards: arguments.shards,
            blocks_per_shard,
            max_logical_blocks_per_shard: blocks_per_shard.saturating_mul(8),
            block_bytes,
            block_tokens: 16,
            spill_dir: arguments.data_dir,
            max_segment_bytes: 64 * 1024 * 1024,
            io_queue_capacity: 1024,
            background_spill: true,
        })
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "cannot create engine"))?,
    );
    let listener = TcpListener::bind(&arguments.bind)?;
    listener.set_nonblocking(true)?;
    println!("listening on {}", listener.local_addr()?);

    let shutdown = Arc::new(AtomicBool::new(false));
    let input_shutdown = Arc::clone(&shutdown);
    let input_thread = thread::Builder::new()
        .name("kvpage-shutdown".to_owned())
        .spawn(move || {
            let stdin = io::stdin();
            let mut line = String::new();
            loop {
                match stdin.lock().read_line(&mut line) {
                    Ok(0) => {
                        input_shutdown.store(true, Ordering::Release);
                        break;
                    }
                    Ok(_) if line.trim() == "shutdown" => {
                        input_shutdown.store(true, Ordering::Release);
                        break;
                    }
                    Ok(_) => line.clear(),
                    Err(_) => {
                        eprintln!("shutdown input failed");
                        input_shutdown.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        })?;

    let blocks = Arc::new(Mutex::new(HashMap::new()));
    let mut clients = Vec::new();
    while !shutdown.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                let engine = Arc::clone(&engine);
                let blocks = Arc::clone(&blocks);
                let shutdown = Arc::clone(&shutdown);
                clients.push(thread::spawn(move || {
                    if serve_connection(stream, engine, blocks, shutdown).is_err() {
                        eprintln!("client connection ended after a protocol error");
                    }
                }));
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(error) => return Err(error),
        }
        let mut index = 0;
        while index < clients.len() {
            if clients[index].is_finished() {
                let client = clients.swap_remove(index);
                if client.join().is_err() {
                    eprintln!("client thread panicked");
                }
            } else {
                index += 1;
            }
        }
    }
    for client in clients {
        if client.join().is_err() {
            eprintln!("client thread panicked");
        }
    }
    if input_thread.join().is_err() {
        eprintln!("shutdown input thread panicked");
    }
    Ok(())
}
