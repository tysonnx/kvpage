use crate::crc32::crc32;
use crate::engine::{EngineStats, KvEngine};
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const MAGIC: u32 = 0x4b56_5750;
pub const VERSION: u8 = 1;
pub const HEADER_BYTES: usize = 20;
pub const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
pub const OPCODE_PUT_BLOCK: u8 = 1;
pub const OPCODE_GET_BLOCK: u8 = 2;
pub const OPCODE_MATCH_PREFIX: u8 = 3;
pub const OPCODE_STATS: u8 = 4;
pub const OPCODE_PING: u8 = 5;
const RESPONSE_FLAG: u16 = 1;

/// payload checksums follow the payload so opcode layouts remain self-contained.
/// the header checksum covers the first 16 bytes, before its checksum field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub opcode: u8,
    pub flags: u16,
    pub request_id: u32,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProtocolStats {
    pub hits: u64,
    pub misses: u64,
    pub cow_forks: u64,
    pub disk_spills: u64,
    pub disk_reloads: u64,
    pub prefetch_hits: u64,
    pub active_ram_bytes: u64,
    pub active_disk_bytes: u64,
}

pub struct ProtocolClient {
    stream: TcpStream,
    next_request_id: u32,
}

pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<Option<Frame>> {
    let mut header = [0; HEADER_BYTES];
    if reader.read(&mut header[..1])? == 0 {
        return Ok(None);
    }
    read_frame_rest(reader, &mut header[1..])?;

    let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
    if magic != MAGIC {
        return Err(invalid_data("invalid frame magic"));
    }
    if header[4] != VERSION {
        return Err(invalid_data("unsupported frame version"));
    }
    let opcode = header[5];
    if !valid_opcode(opcode) {
        return Err(invalid_data("unknown frame opcode"));
    }
    let flags = u16::from_le_bytes(header[6..8].try_into().unwrap());
    if flags & !RESPONSE_FLAG != 0 {
        return Err(invalid_data("unknown frame flags"));
    }
    let request_id = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let payload_len = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    if payload_len > MAX_FRAME_BYTES {
        return Err(invalid_data("frame payload exceeds limit"));
    }
    let expected_header_crc = u32::from_le_bytes(header[16..20].try_into().unwrap());
    if crc32(&header[..16]) != expected_header_crc {
        return Err(invalid_data("frame header checksum mismatch"));
    }

    let mut payload = Vec::new();
    payload.try_reserve_exact(payload_len).map_err(|_| {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            "frame payload allocation failed",
        )
    })?;
    payload.resize(payload_len, 0);
    read_frame_rest(reader, &mut payload)?;
    let mut checksum = [0; 4];
    read_frame_rest(reader, &mut checksum)?;
    if crc32(&payload) != u32::from_le_bytes(checksum) {
        return Err(invalid_data("frame payload checksum mismatch"));
    }
    Ok(Some(Frame {
        opcode,
        flags,
        request_id,
        payload,
    }))
}

pub fn write_frame<W: Write>(writer: &mut W, frame: &Frame) -> io::Result<()> {
    if !valid_opcode(frame.opcode) || frame.payload.len() > MAX_FRAME_BYTES {
        return Err(invalid_data("frame exceeds protocol limits"));
    }
    let payload_len = u32::try_from(frame.payload.len())
        .map_err(|_| invalid_data("frame payload exceeds protocol limits"))?;
    let mut header = [0; HEADER_BYTES];
    header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    header[4] = VERSION;
    header[5] = frame.opcode;
    header[6..8].copy_from_slice(&frame.flags.to_le_bytes());
    header[8..12].copy_from_slice(&frame.request_id.to_le_bytes());
    header[12..16].copy_from_slice(&payload_len.to_le_bytes());
    let header_checksum = crc32(&header[..16]);
    header[16..20].copy_from_slice(&header_checksum.to_le_bytes());
    writer.write_all(&header)?;
    writer.write_all(&frame.payload)?;
    writer.write_all(&crc32(&frame.payload).to_le_bytes())
}

impl ProtocolClient {
    pub fn connect(address: &str) -> io::Result<Self> {
        Ok(Self {
            stream: TcpStream::connect(address)?,
            next_request_id: 1,
        })
    }

    pub fn put_block(
        &mut self,
        content_hash: u64,
        tokens: &[u32],
        kv_bytes: &[u8],
    ) -> io::Result<()> {
        let tokens_len = u32::try_from(tokens.len())
            .map_err(|_| invalid_data("token sequence exceeds protocol limits"))?;
        let payload_len = tokens
            .len()
            .checked_mul(4)
            .and_then(|length| length.checked_add(12))
            .and_then(|length| length.checked_add(kv_bytes.len()))
            .filter(|length| *length <= MAX_FRAME_BYTES)
            .ok_or_else(|| invalid_data("frame payload exceeds protocol limits"))?;
        let mut payload = Vec::with_capacity(payload_len);
        payload.extend_from_slice(&content_hash.to_le_bytes());
        payload.extend_from_slice(&tokens_len.to_le_bytes());
        for token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        payload.extend_from_slice(kv_bytes);
        let response = self.transact(OPCODE_PUT_BLOCK, payload)?;
        expect_success(&response.payload)
    }

    pub fn get_block(&mut self, content_hash: u64) -> io::Result<Option<Vec<u8>>> {
        let response = self.transact(OPCODE_GET_BLOCK, content_hash.to_le_bytes().to_vec())?;
        if response.payload.first() == Some(&1) {
            return Ok(None);
        }
        if response.payload.len() < 5 || response.payload[0] != 0 {
            return Err(invalid_data("block retrieval failed"));
        }
        let expected = u32::from_le_bytes(response.payload[1..5].try_into().unwrap());
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(response.payload.len() - 5)
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "block payload allocation failed",
                )
            })?;
        bytes.extend_from_slice(&response.payload[5..]);
        if crc32(&bytes) != expected {
            return Err(invalid_data("block checksum mismatch"));
        }
        Ok(Some(bytes))
    }

    pub fn match_prefix(&mut self, tokens: &[u32]) -> io::Result<(u32, Vec<u32>)> {
        let tokens_len = u32::try_from(tokens.len())
            .map_err(|_| invalid_data("token sequence exceeds protocol limits"))?;
        let payload_len = tokens
            .len()
            .checked_mul(4)
            .and_then(|length| length.checked_add(4))
            .filter(|length| *length <= MAX_FRAME_BYTES)
            .ok_or_else(|| invalid_data("frame payload exceeds protocol limits"))?;
        let mut payload = Vec::with_capacity(payload_len);
        payload.extend_from_slice(&tokens_len.to_le_bytes());
        for token in tokens {
            payload.extend_from_slice(&token.to_le_bytes());
        }
        let response = self.transact(OPCODE_MATCH_PREFIX, payload)?;
        if response.payload.len() < 8 {
            return Err(invalid_data("prefix response is truncated"));
        }
        let matched_tokens = u32::from_le_bytes(response.payload[0..4].try_into().unwrap());
        let block_count = u32::from_le_bytes(response.payload[4..8].try_into().unwrap()) as usize;
        let expected_len = 8_usize
            .checked_add(
                block_count
                    .checked_mul(4)
                    .ok_or_else(|| invalid_data("prefix response block count overflow"))?,
            )
            .ok_or_else(|| invalid_data("prefix response length overflow"))?;
        if expected_len != response.payload.len() {
            return Err(invalid_data("prefix response length mismatch"));
        }
        let mut block_ids = Vec::new();
        block_ids.try_reserve_exact(block_count).map_err(|_| {
            io::Error::new(io::ErrorKind::OutOfMemory, "block id allocation failed")
        })?;
        for chunk in response.payload[8..].as_chunks::<4>().0 {
            block_ids.push(u32::from_le_bytes(*chunk));
        }
        Ok((matched_tokens, block_ids))
    }

    pub fn stats(&mut self) -> io::Result<ProtocolStats> {
        let response = self.transact(OPCODE_STATS, Vec::new())?;
        if response.payload.len() != 64 {
            return Err(invalid_data("stats response length mismatch"));
        }
        let mut values = [0_u64; 8];
        for (index, chunk) in response.payload.as_chunks::<8>().0.iter().enumerate() {
            values[index] = u64::from_le_bytes(*chunk);
        }
        Ok(ProtocolStats {
            hits: values[0],
            misses: values[1],
            cow_forks: values[2],
            disk_spills: values[3],
            disk_reloads: values[4],
            prefetch_hits: values[5],
            active_ram_bytes: values[6],
            active_disk_bytes: values[7],
        })
    }

    pub fn ping(&mut self) -> io::Result<()> {
        let response = self.transact(OPCODE_PING, Vec::new())?;
        if response.payload == b"PONG" {
            Ok(())
        } else {
            Err(invalid_data("invalid ping response"))
        }
    }

    fn transact(&mut self, opcode: u8, payload: Vec<u8>) -> io::Result<Frame> {
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        write_frame(
            &mut self.stream,
            &Frame {
                opcode,
                flags: 0,
                request_id,
                payload,
            },
        )?;
        let response = read_frame(&mut self.stream)?
            .ok_or_else(|| invalid_data("server closed before replying"))?;
        if response.opcode != opcode
            || response.request_id != request_id
            || response.flags != RESPONSE_FLAG
        {
            return Err(invalid_data("response does not match request"));
        }
        Ok(response)
    }
}

pub fn serve_connection(
    mut stream: TcpStream,
    engine: Arc<KvEngine>,
    blocks: Arc<Mutex<HashMap<u64, u32>>>,
    shutdown: Arc<AtomicBool>,
) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_millis(500)))?;
    loop {
        if shutdown.load(Ordering::Acquire) {
            return Ok(());
        }
        let frame = match read_frame(&mut stream) {
            Ok(Some(frame)) => frame,
            Ok(None) => return Ok(()),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                ) =>
            {
                if shutdown.load(Ordering::Acquire) {
                    return Ok(());
                }
                continue;
            }
            Err(error) => return Err(error),
        };
        let response = dispatch(&engine, &blocks, frame);
        write_frame(&mut stream, &response)?;
    }
}

fn dispatch(engine: &KvEngine, blocks: &Mutex<HashMap<u64, u32>>, request: Frame) -> Frame {
    let payload = if request.flags != 0 {
        error_response()
    } else {
        match request.opcode {
            OPCODE_PUT_BLOCK => put_block(engine, blocks, &request.payload),
            OPCODE_GET_BLOCK => get_block(engine, blocks, &request.payload),
            OPCODE_MATCH_PREFIX => match_prefix(engine, &request.payload),
            OPCODE_STATS => stats(engine, &request.payload),
            OPCODE_PING if request.payload.is_empty() => b"PONG".to_vec(),
            OPCODE_PING => error_response(),
            _ => error_response(),
        }
    };
    Frame {
        opcode: request.opcode,
        flags: RESPONSE_FLAG,
        request_id: request.request_id,
        payload,
    }
}

fn put_block(engine: &KvEngine, blocks: &Mutex<HashMap<u64, u32>>, payload: &[u8]) -> Vec<u8> {
    if payload.len() < 12 {
        return error_response();
    }
    let content_hash = u64::from_le_bytes(payload[0..8].try_into().unwrap());
    let tokens_len = u32::from_le_bytes(payload[8..12].try_into().unwrap()) as usize;
    if tokens_len != engine.block_tokens() {
        return error_response();
    }
    let token_bytes = match tokens_len.checked_mul(4) {
        Some(token_bytes) => token_bytes,
        None => return error_response(),
    };
    let data_offset = match 12_usize.checked_add(token_bytes) {
        Some(offset) => offset,
        None => return error_response(),
    };
    let Some(expected_len) = data_offset.checked_add(engine.block_bytes()) else {
        return error_response();
    };
    if payload.len() != expected_len {
        return error_response();
    }
    let Some(tokens) = decode_tokens(&payload[12..data_offset]) else {
        return error_response();
    };
    let block_id = match engine.alloc_block() {
        Ok(block_id) => block_id,
        Err(_) => return error_response(),
    };
    if engine
        .write_block(block_id, &payload[data_offset..])
        .is_err()
        || engine.insert_prefix(&tokens, &[block_id]).is_err()
    {
        return error_response();
    }
    blocks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(content_hash, block_id);
    vec![0]
}

fn get_block(engine: &KvEngine, blocks: &Mutex<HashMap<u64, u32>>, payload: &[u8]) -> Vec<u8> {
    if payload.len() != 8 {
        return error_response();
    }
    let content_hash = u64::from_le_bytes(payload.try_into().unwrap());
    let block_id = blocks
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&content_hash)
        .copied();
    let Some(block_id) = block_id else {
        return vec![1];
    };
    let Ok(bytes) = engine.read_block(block_id) else {
        return error_response();
    };
    let mut response = Vec::with_capacity(5 + bytes.len());
    response.push(0);
    response.extend_from_slice(&crc32(&bytes).to_le_bytes());
    response.extend_from_slice(&bytes);
    response
}

fn match_prefix(engine: &KvEngine, payload: &[u8]) -> Vec<u8> {
    if payload.len() < 4 {
        return error_response();
    }
    let tokens_len = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
    let token_bytes = match tokens_len.checked_mul(4) {
        Some(bytes) => bytes,
        None => return error_response(),
    };
    let Some(expected_len) = 4_usize.checked_add(token_bytes) else {
        return error_response();
    };
    if payload.len() != expected_len {
        return error_response();
    }
    let Some(tokens) = decode_tokens(&payload[4..]) else {
        return error_response();
    };
    let Ok(result) = engine.match_prefix(&tokens) else {
        return error_response();
    };
    let matched_tokens = match u32::try_from(result.matched_tokens) {
        Ok(matched_tokens) => matched_tokens,
        Err(_) => {
            for &block_id in result.block_ids() {
                let _ = engine.unpin_block(block_id);
            }
            return error_response();
        }
    };
    let block_count = match u32::try_from(result.block_ids().len()) {
        Ok(block_count) => block_count,
        Err(_) => {
            for &block_id in result.block_ids() {
                let _ = engine.unpin_block(block_id);
            }
            return error_response();
        }
    };
    let mut response = Vec::with_capacity(8 + result.block_ids().len() * 4);
    response.extend_from_slice(&matched_tokens.to_le_bytes());
    response.extend_from_slice(&block_count.to_le_bytes());
    for &block_id in result.block_ids() {
        response.extend_from_slice(&block_id.to_le_bytes());
        let _ = engine.unpin_block(block_id);
    }
    response
}

fn stats(engine: &KvEngine, payload: &[u8]) -> Vec<u8> {
    if !payload.is_empty() {
        return error_response();
    }
    let stats: EngineStats = engine.stats();
    let mut response = Vec::with_capacity(64);
    for value in [
        stats.hits,
        stats.misses,
        stats.cow_forks,
        stats.disk_spills,
        stats.disk_reloads,
        stats.prefetch_hits,
        stats.active_ram_bytes,
        stats.active_disk_bytes,
    ] {
        response.extend_from_slice(&value.to_le_bytes());
    }
    response
}

fn expect_success(payload: &[u8]) -> io::Result<()> {
    match payload {
        [0] => Ok(()),
        _ => Err(invalid_data("server rejected request")),
    }
}

fn decode_tokens(bytes: &[u8]) -> Option<Vec<u32>> {
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut tokens = Vec::new();
    tokens.try_reserve_exact(bytes.len() / 4).ok()?;
    for chunk in bytes.as_chunks::<4>().0 {
        tokens.push(u32::from_le_bytes(*chunk));
    }
    Some(tokens)
}

fn error_response() -> Vec<u8> {
    vec![0xff]
}

fn valid_opcode(opcode: u8) -> bool {
    matches!(
        opcode,
        OPCODE_PUT_BLOCK | OPCODE_GET_BLOCK | OPCODE_MATCH_PREFIX | OPCODE_STATS | OPCODE_PING
    )
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_frame_rest<R: Read>(reader: &mut R, output: &mut [u8]) -> io::Result<()> {
    reader.read_exact(output).map_err(|error| {
        if matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        ) {
            io::Error::new(io::ErrorKind::UnexpectedEof, "frame ended during a read")
        } else {
            error
        }
    })
}
