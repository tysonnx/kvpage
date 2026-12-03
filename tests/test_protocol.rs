use kvpage::crc32::crc32;
use kvpage::engine::{EngineConfig, KvEngine};
use kvpage::protocol::serve_connection;
use kvpage::protocol::{
    read_frame, write_frame, Frame, ProtocolClient, HEADER_BYTES, MAGIC, MAX_FRAME_BYTES,
    OPCODE_PING, VERSION,
};
use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "kvpage_protocol_{label}_{}_{}",
        std::process::id(),
        nonce
    ))
}

#[test]
fn tcp_transfer_matches_and_returns_crc_checked_kv_bytes() {
    let dir = temp_dir("transfer");
    let engine = Arc::new(
        KvEngine::new(EngineConfig {
            num_shards: 2,
            blocks_per_shard: 8,
            max_logical_blocks_per_shard: 32,
            block_bytes: 64,
            block_tokens: 2,
            spill_dir: dir.clone(),
            max_segment_bytes: 4096,
            io_queue_capacity: 32,
            background_spill: true,
        })
        .unwrap(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let blocks = Arc::new(Mutex::new(HashMap::new()));
    let shutdown = Arc::new(AtomicBool::new(false));
    let server_engine = Arc::clone(&engine);
    let server_blocks = Arc::clone(&blocks);
    let server_shutdown = Arc::clone(&shutdown);
    let server = thread::spawn(move || {
        let mut clients = Vec::new();
        for _ in 0..2 {
            let (stream, _) = listener.accept().unwrap();
            let engine = Arc::clone(&server_engine);
            let blocks = Arc::clone(&server_blocks);
            let shutdown = Arc::clone(&server_shutdown);
            clients.push(thread::spawn(move || {
                serve_connection(stream, engine, blocks, shutdown).unwrap();
            }));
        }
        for client in clients {
            client.join().unwrap();
        }
    });

    let mut prefill = ProtocolClient::connect(&address.to_string()).unwrap();
    let expected = [0x6d; 64];
    prefill.put_block(0x1234, &[31, 32], &expected).unwrap();
    let mut decode = ProtocolClient::connect(&address.to_string()).unwrap();
    let (matched_tokens, block_ids) = decode.match_prefix(&[31, 32]).unwrap();
    assert_eq!(matched_tokens, 2);
    assert_eq!(block_ids.len(), 1);
    assert_eq!(decode.get_block(0x1234).unwrap(), Some(expected.to_vec()));
    decode.ping().unwrap();
    assert!(decode.stats().unwrap().hits >= 1);

    drop(prefill);
    drop(decode);
    server.join().unwrap();
    drop(engine);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn malformed_headers_payloads_and_oversized_frames_are_rejected() {
    let frame = Frame {
        opcode: OPCODE_PING,
        flags: 0,
        request_id: 7,
        payload: vec![1, 2, 3],
    };
    let mut encoded = Vec::new();
    write_frame(&mut encoded, &frame).unwrap();

    let mut bad_header = encoded.clone();
    bad_header[8] ^= 0x40;
    assert!(read_frame(&mut Cursor::new(bad_header)).is_err());

    let mut bad_payload = encoded;
    bad_payload[HEADER_BYTES] ^= 0x40;
    assert!(read_frame(&mut Cursor::new(bad_payload)).is_err());

    let mut oversized_header = [0; HEADER_BYTES];
    oversized_header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    oversized_header[4] = VERSION;
    oversized_header[5] = OPCODE_PING;
    oversized_header[12..16].copy_from_slice(&((MAX_FRAME_BYTES as u32) + 1).to_le_bytes());
    let header_checksum = crc32(&oversized_header[..16]);
    oversized_header[16..20].copy_from_slice(&header_checksum.to_le_bytes());
    assert!(read_frame(&mut Cursor::new(oversized_header)).is_err());
}
