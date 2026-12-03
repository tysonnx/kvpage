use kvpage::compress::{compress, decompress};
use kvpage::crc32::crc32;

#[test]
fn repeated_data_round_trips_as_compressed_data() {
    let input = b"attention-cache-block/".repeat(512);
    let encoded = compress(&input);

    assert!(encoded.compressed);
    assert!(encoded.bytes.len() < input.len());
    assert_eq!(decompress(&encoded.bytes, input.len()).unwrap(), input);
}

#[test]
fn high_entropy_data_uses_raw_fallback() {
    let mut state = 0x9e37_79b9_u32;
    let input: Vec<u8> = (0..4096)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect();
    let encoded = compress(&input);

    assert!(!encoded.compressed);
    assert_eq!(encoded.bytes, input);
}

#[test]
fn malformed_streams_are_rejected() {
    assert!(decompress(&[0x10, b'a'], 4).is_err());
    assert!(decompress(&[0x00, 0x00, 0x00], 4).is_err());
    assert!(decompress(&[0xf0], 15).is_err());
    assert!(decompress(&[], usize::MAX).is_err());
}

#[test]
fn checksum_matches_ieee_crc32() {
    assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
}
