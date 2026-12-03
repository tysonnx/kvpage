use kvpage::segment::SegmentStore;
use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("kvpage_{label}_{}_{}", std::process::id(), nonce))
}

fn noisy_bytes(length: usize) -> Vec<u8> {
    let mut state = 0xa341_316c_u32;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect()
}

#[test]
fn compressed_and_raw_records_round_trip() {
    let dir = temp_dir("roundtrip");
    let compressed = b"shared-prefix-kv-page".repeat(256);
    let raw = noisy_bytes(512);
    let (compressed_loc, raw_loc);
    {
        let mut store = SegmentStore::open(&dir, 1 << 20).unwrap();
        compressed_loc = store.append_block(9, 91, &compressed).unwrap();
        raw_loc = store.append_block(10, 101, &raw).unwrap();
        assert!(compressed_loc.compressed);
        assert!(!raw_loc.compressed);
        assert_eq!(store.read_block(compressed_loc).unwrap(), compressed);
        assert_eq!(store.read_block(raw_loc).unwrap(), raw);
    }
    let recovered = SegmentStore::recover(&dir).unwrap();
    assert_eq!(recovered.blocks.len(), 2);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn segment_files_roll_over_at_the_configured_limit() {
    let dir = temp_dir("rollover");
    let mut store = SegmentStore::open(&dir, 200).unwrap();
    let payload = noisy_bytes(100);
    let first = store.append_block(1, 11, &payload).unwrap();
    let second = store.append_block(2, 22, &payload).unwrap();

    assert_eq!(first.segment_id, 1);
    assert_eq!(second.segment_id, 2);
    assert_eq!(store.segment_count(), 2);
    assert!(dir.join("seg_000001.kvp").exists());
    assert!(dir.join("seg_000002.kvp").exists());
    drop(store);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn recovery_truncates_a_torn_record_tail() {
    let dir = temp_dir("torn");
    let payload = b"durable kv payload".repeat(32);
    let location;
    {
        let mut store = SegmentStore::open(&dir, 1 << 20).unwrap();
        location = store.append_block(3, 33, &payload).unwrap();
    }
    let path = dir.join("seg_000001.kvp");
    let valid_len = fs::metadata(&path).unwrap().len();
    let mut file = OpenOptions::new().append(true).open(&path).unwrap();
    file.write_all(&[0x47, 0x50, 0x56, 0x4b, 1, 0, 0]).unwrap();
    drop(file);

    let recovered = SegmentStore::recover(&dir).unwrap();
    assert_eq!(recovered.blocks.len(), 1);
    assert_eq!(fs::metadata(&path).unwrap().len(), valid_len);
    let store = SegmentStore::open(&dir, 1 << 20).unwrap();
    assert_eq!(store.read_block(location).unwrap(), payload);
    drop(store);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn recovery_rejects_oversized_record_lengths_before_allocating_payloads() {
    let dir = temp_dir("oversized");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("seg_000001.kvp");
    let mut header = [0_u8; 36];
    header[0..4].copy_from_slice(&0x4b56_5047_u32.to_le_bytes());
    header[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    header[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
    fs::write(&path, header).unwrap();

    let recovered = SegmentStore::recover(&dir).unwrap();

    assert!(recovered.blocks.is_empty());
    assert_eq!(fs::metadata(&path).unwrap().len(), 0);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bit_flip_is_rejected_by_crc32() {
    let dir = temp_dir("bitflip");
    let payload = b"checksum-protected-kv-data".repeat(16);
    let location;
    {
        let mut store = SegmentStore::open(&dir, 1 << 20).unwrap();
        location = store.append_block(4, 44, &payload).unwrap();
    }
    let path = dir.join("seg_000001.kvp");
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let payload_offset = location.offset + 36;
    file.seek(SeekFrom::Start(payload_offset)).unwrap();
    let mut byte = [0];
    std::io::Read::read_exact(&mut file, &mut byte).unwrap();
    file.seek(SeekFrom::Start(payload_offset)).unwrap();
    file.write_all(&[byte[0] ^ 0x80]).unwrap();

    let store = SegmentStore::open(&dir, 1 << 20).unwrap();
    assert!(store.read_block(location).is_err());
    drop(store);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn compaction_moves_live_records_and_removes_dead_majority_segment() {
    let dir = temp_dir("compact");
    let payload = noisy_bytes(100);
    let mut store = SegmentStore::open(&dir, 700).unwrap();
    let mut locations = Vec::new();
    for block_id in 0..5 {
        locations.push(
            store
                .append_block(block_id, block_id + 100, &payload)
                .unwrap(),
        );
    }
    let second_segment = store.append_block(9, 109, &payload).unwrap();
    assert_eq!(locations[0].segment_id, 1);
    assert_eq!(second_segment.segment_id, 2);
    for location in &locations[..4] {
        store.mark_dead(*location).unwrap();
    }

    let relocations = store.compact_if_needed().unwrap();

    assert_eq!(relocations.len(), 1);
    assert!(!dir.join("seg_000001.kvp").exists());
    assert_eq!(store.read_block(relocations[0].1).unwrap(), payload);
    assert_eq!(store.read_block(second_segment).unwrap(), payload);
    drop(store);
    fs::remove_dir_all(dir).unwrap();
}
