use crate::compress::{compress, decompress, MAX_DECOMPRESSED_LEN};
use crate::crc32::crc32_parts;
use crate::error::{Error, Result};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const MAGIC: u32 = 0x4b56_5047;
const HEADER_LEN: usize = 36;
const FLAG_COMPRESSED: u16 = 1;
const MAX_RECORD_LEN: usize = MAX_DECOMPRESSED_LEN;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskLocation {
    pub segment_id: u32,
    pub offset: u64,
    pub raw_len: u32,
    pub stored_len: u32,
    pub compressed: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredBlock {
    pub block_id: u64,
    pub content_hash: u64,
    pub location: DiskLocation,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RecoveredIndex {
    pub blocks: Vec<RecoveredBlock>,
}

#[derive(Clone)]
struct Record {
    block_id: u64,
    content_hash: u64,
    location: DiskLocation,
    record_len: u64,
    live: bool,
}

struct Segment {
    id: u32,
    bytes: u64,
    records: Vec<Record>,
}

pub struct SegmentStore {
    dir: PathBuf,
    max_segment_bytes: u64,
    active_id: u32,
    segments: Vec<Segment>,
}

impl SegmentStore {
    pub fn open(dir: &Path, max_segment_bytes: u64) -> Result<Self> {
        if max_segment_bytes <= HEADER_LEN as u64 {
            return Err(Error::InvalidInput("segment size limit is too small"));
        }
        fs::create_dir_all(dir)
            .map_err(|_| Error::InvalidState("cannot create segment directory"))?;
        Self::recover(dir)?;
        let mut segments = read_segments(dir)?;
        if segments.is_empty() {
            segments.push(Segment {
                id: 1,
                bytes: 0,
                records: Vec::new(),
            });
        }
        let active_id = segments.last().map(|segment| segment.id).unwrap_or(1);
        Ok(Self {
            dir: dir.to_path_buf(),
            max_segment_bytes,
            active_id,
            segments,
        })
    }

    pub fn recover(dir: &Path) -> Result<RecoveredIndex> {
        if !dir.exists() {
            return Ok(RecoveredIndex::default());
        }
        let mut paths = segment_paths(dir)?;
        paths.sort_by_key(|(id, _)| *id);
        let mut index = RecoveredIndex::default();
        for (segment_id, path) in paths {
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .map_err(|_| Error::InvalidState("cannot open segment for recovery"))?;
            let file_len = file
                .metadata()
                .map_err(|_| Error::InvalidState("cannot read segment metadata"))?
                .len();
            let mut offset = 0_u64;
            while offset < file_len {
                let remaining = file_len - offset;
                if remaining < HEADER_LEN as u64 {
                    file.set_len(offset)
                        .map_err(|_| Error::InvalidState("cannot truncate torn segment tail"))?;
                    break;
                }
                let record = read_record(&mut file, segment_id, offset, file_len);
                match record {
                    Ok((block_id, content_hash, location, record_len)) => {
                        offset += record_len;
                        index.blocks.push(RecoveredBlock {
                            block_id,
                            content_hash,
                            location,
                        });
                    }
                    Err(error) => {
                        if is_trailing_record(&mut file, offset, file_len)? {
                            file.set_len(offset).map_err(|_| {
                                Error::InvalidState("cannot truncate corrupt segment tail")
                            })?;
                            break;
                        }
                        return Err(error);
                    }
                }
            }
        }
        Ok(index)
    }

    pub fn append_block(
        &mut self,
        block_id: u64,
        content_hash: u64,
        raw: &[u8],
    ) -> Result<DiskLocation> {
        if raw.len() > MAX_RECORD_LEN {
            return Err(Error::InvalidInput("block exceeds supported record size"));
        }
        let raw_len = u32::try_from(raw.len())
            .map_err(|_| Error::InvalidInput("block exceeds supported record size"))?;
        let encoded = compress(raw);
        let stored_len = u32::try_from(encoded.bytes.len())
            .map_err(|_| Error::InvalidInput("stored block exceeds supported record size"))?;
        let record_len = HEADER_LEN as u64 + u64::from(stored_len);
        if record_len > (MAX_RECORD_LEN + HEADER_LEN) as u64 {
            return Err(Error::InvalidInput("record exceeds supported size"));
        }
        let active_index = self.active_index()?;
        if self.segments[active_index].bytes != 0
            && self.segments[active_index].bytes + record_len > self.max_segment_bytes
        {
            self.active_id = self
                .active_id
                .checked_add(1)
                .ok_or(Error::InvalidState("segment id overflow"))?;
            self.segments.push(Segment {
                id: self.active_id,
                bytes: 0,
                records: Vec::new(),
            });
        }
        let active_index = self.active_index()?;
        let segment_id = self.segments[active_index].id;
        let offset = self.segments[active_index].bytes;
        let location = DiskLocation {
            segment_id,
            offset,
            raw_len,
            stored_len,
            compressed: encoded.compressed,
        };
        let mut header = encode_header(
            flags(encoded.compressed),
            block_id,
            content_hash,
            raw_len,
            stored_len,
            0,
        );
        let checksum = checksum_record(&header, &encoded.bytes);
        header[32..36].copy_from_slice(&checksum.to_le_bytes());

        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(segment_path(&self.dir, segment_id))
            .map_err(|_| Error::InvalidState("cannot open active segment"))?;
        file.write_all(&header)
            .and_then(|_| file.write_all(&encoded.bytes))
            .and_then(|_| file.sync_data())
            .map_err(|_| Error::InvalidState("cannot append segment record"))?;

        let segment = &mut self.segments[active_index];
        segment.bytes += record_len;
        segment.records.push(Record {
            block_id,
            content_hash,
            location,
            record_len,
            live: true,
        });
        Ok(location)
    }

    pub fn read_block(&self, location: DiskLocation) -> Result<Vec<u8>> {
        let path = segment_path(&self.dir, location.segment_id);
        let mut file = File::open(path).map_err(|_| Error::InvalidState("cannot open segment"))?;
        let file_len = file
            .metadata()
            .map_err(|_| Error::InvalidState("cannot read segment metadata"))?
            .len();
        let (block_id, _, found, _) =
            read_record(&mut file, location.segment_id, location.offset, file_len)?;
        if found != location {
            return Err(Error::CorruptData("disk location does not match record"));
        }
        let payload = read_payload(&mut file, location)?;
        if location.compressed {
            decompress(&payload, location.raw_len as usize)
        } else if payload.len() == location.raw_len as usize {
            Ok(payload)
        } else {
            let _ = block_id;
            Err(Error::CorruptData("raw block length mismatch"))
        }
    }

    pub fn mark_dead(&mut self, location: DiskLocation) -> Result<()> {
        let segment = self
            .segments
            .iter_mut()
            .find(|segment| segment.id == location.segment_id)
            .ok_or(Error::InvalidState("segment not found"))?;
        let record = segment
            .records
            .iter_mut()
            .find(|record| record.location == location)
            .ok_or(Error::InvalidState("segment record not found"))?;
        if !record.live {
            return Err(Error::InvalidState("segment record is already dead"));
        }
        record.live = false;
        Ok(())
    }

    pub fn compact_if_needed(&mut self) -> Result<Vec<(DiskLocation, DiskLocation)>> {
        let candidate_ids: Vec<u32> = self
            .segments
            .iter()
            .filter(|segment| {
                segment.id != self.active_id
                    && segment.bytes != 0
                    && segment
                        .records
                        .iter()
                        .filter(|record| !record.live)
                        .map(|record| record.record_len)
                        .sum::<u64>()
                        .saturating_mul(2)
                        > segment.bytes
            })
            .map(|segment| segment.id)
            .collect();
        let mut moved = Vec::new();
        for segment_id in candidate_ids {
            let records: Vec<Record> = self
                .segments
                .iter()
                .find(|segment| segment.id == segment_id)
                .map(|segment| {
                    segment
                        .records
                        .iter()
                        .filter(|record| record.live)
                        .cloned()
                        .collect()
                })
                .ok_or(Error::InvalidState("segment disappeared during compaction"))?;
            let mut replacements = Vec::with_capacity(records.len());
            for record in &records {
                let raw = self.read_block(record.location)?;
                let replacement = self.append_block(record.block_id, record.content_hash, &raw)?;
                replacements.push((record.location, replacement));
            }
            let path = segment_path(&self.dir, segment_id);
            fs::remove_file(path)
                .map_err(|_| Error::InvalidState("cannot remove compacted segment"))?;
            self.segments.retain(|segment| segment.id != segment_id);
            moved.extend(replacements);
        }
        Ok(moved)
    }

    pub fn live_bytes(&self, segment_id: u32) -> Option<u64> {
        self.segments
            .iter()
            .find(|segment| segment.id == segment_id)
            .map(|segment| {
                segment
                    .records
                    .iter()
                    .filter(|record| record.live)
                    .map(|record| record.record_len)
                    .sum()
            })
    }

    pub fn segment_count(&self) -> usize {
        self.segments.len()
    }

    fn active_index(&self) -> Result<usize> {
        self.segments
            .iter()
            .position(|segment| segment.id == self.active_id)
            .ok_or(Error::InvalidState("active segment is missing"))
    }
}

fn read_segments(dir: &Path) -> Result<Vec<Segment>> {
    let mut paths = segment_paths(dir)?;
    paths.sort_by_key(|(id, _)| *id);
    let mut segments = Vec::with_capacity(paths.len());
    for (segment_id, path) in paths {
        let mut file = File::open(&path).map_err(|_| Error::InvalidState("cannot open segment"))?;
        let file_len = file
            .metadata()
            .map_err(|_| Error::InvalidState("cannot read segment metadata"))?
            .len();
        let mut offset = 0;
        let mut records = Vec::new();
        while offset < file_len {
            let (block_id, content_hash, location, record_len) =
                read_record(&mut file, segment_id, offset, file_len)?;
            records.push(Record {
                block_id,
                content_hash,
                location,
                record_len,
                live: true,
            });
            offset += record_len;
        }
        segments.push(Segment {
            id: segment_id,
            bytes: file_len,
            records,
        });
    }
    Ok(segments)
}

fn segment_paths(dir: &Path) -> Result<Vec<(u32, PathBuf)>> {
    let entries =
        fs::read_dir(dir).map_err(|_| Error::InvalidState("cannot scan segment directory"))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|_| Error::InvalidState("cannot read directory entry"))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if let Some(id) = name
            .strip_prefix("seg_")
            .and_then(|name| name.strip_suffix(".kvp"))
            .and_then(|digits| digits.parse::<u32>().ok())
        {
            paths.push((id, entry.path()));
        }
    }
    Ok(paths)
}

fn segment_path(dir: &Path, segment_id: u32) -> PathBuf {
    dir.join(format!("seg_{segment_id:06}.kvp"))
}

fn flags(compressed: bool) -> u16 {
    if compressed {
        FLAG_COMPRESSED
    } else {
        0
    }
}

fn encode_header(
    flags: u16,
    block_id: u64,
    content_hash: u64,
    raw_len: u32,
    stored_len: u32,
    checksum: u32,
) -> [u8; HEADER_LEN] {
    let mut header = [0; HEADER_LEN];
    header[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    header[4..6].copy_from_slice(&flags.to_le_bytes());
    header[6..8].copy_from_slice(&0_u16.to_le_bytes());
    header[8..16].copy_from_slice(&block_id.to_le_bytes());
    header[16..24].copy_from_slice(&content_hash.to_le_bytes());
    header[24..28].copy_from_slice(&raw_len.to_le_bytes());
    header[28..32].copy_from_slice(&stored_len.to_le_bytes());
    header[32..36].copy_from_slice(&checksum.to_le_bytes());
    header
}

fn read_record(
    file: &mut File,
    segment_id: u32,
    offset: u64,
    file_len: u64,
) -> Result<(u64, u64, DiskLocation, u64)> {
    if offset
        .checked_add(HEADER_LEN as u64)
        .is_none_or(|end| end > file_len)
    {
        return Err(Error::CorruptData("truncated segment header"));
    }
    file.seek(SeekFrom::Start(offset))
        .map_err(|_| Error::InvalidState("cannot seek segment"))?;
    let mut header = [0; HEADER_LEN];
    file.read_exact(&mut header)
        .map_err(|_| Error::CorruptData("truncated segment header"))?;
    let magic = u32::from_le_bytes(header[0..4].try_into().unwrap());
    if magic != MAGIC {
        return Err(Error::CorruptData("invalid segment record magic"));
    }
    let record_flags = u16::from_le_bytes(header[4..6].try_into().unwrap());
    if record_flags & !FLAG_COMPRESSED != 0
        || u16::from_le_bytes(header[6..8].try_into().unwrap()) != 0
    {
        return Err(Error::CorruptData("invalid segment record flags"));
    }
    let block_id = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let content_hash = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let raw_len = u32::from_le_bytes(header[24..28].try_into().unwrap());
    let stored_len = u32::from_le_bytes(header[28..32].try_into().unwrap());
    let stored_len_usize = stored_len as usize;
    let record_len = (HEADER_LEN as u64).checked_add(u64::from(stored_len));
    let record_end = record_len.and_then(|length| offset.checked_add(length));
    if raw_len as usize > MAX_RECORD_LEN
        || stored_len_usize > MAX_RECORD_LEN
        || record_len.is_none_or(|length| length > (MAX_RECORD_LEN + HEADER_LEN) as u64)
        || record_end.is_none_or(|end| end > file_len)
    {
        return Err(Error::CorruptData("invalid segment record length"));
    }
    let location = DiskLocation {
        segment_id,
        offset,
        raw_len,
        stored_len,
        compressed: record_flags & FLAG_COMPRESSED != 0,
    };
    let payload = read_payload(file, location)?;
    let stored_checksum = u32::from_le_bytes(header[32..36].try_into().unwrap());
    header[32..36].fill(0);
    if checksum_record(&header, &payload) != stored_checksum {
        return Err(Error::CorruptData("segment record checksum mismatch"));
    }
    if location.compressed {
        let _ = decompress(&payload, raw_len as usize)?;
    } else if raw_len != stored_len {
        return Err(Error::CorruptData("raw segment lengths do not match"));
    }
    Ok((
        block_id,
        content_hash,
        location,
        HEADER_LEN as u64 + u64::from(stored_len),
    ))
}

fn read_payload(file: &mut File, location: DiskLocation) -> Result<Vec<u8>> {
    let length = location.stored_len as usize;
    let mut payload = Vec::new();
    payload
        .try_reserve_exact(length)
        .map_err(|_| Error::OutOfMemory)?;
    payload.resize(length, 0);
    file.seek(SeekFrom::Start(location.offset + HEADER_LEN as u64))
        .map_err(|_| Error::InvalidState("cannot seek segment payload"))?;
    file.read_exact(&mut payload)
        .map_err(|_| Error::CorruptData("truncated segment payload"))?;
    Ok(payload)
}

fn checksum_record(header: &[u8; HEADER_LEN], payload: &[u8]) -> u32 {
    crc32_parts(&[header, payload])
}

fn is_trailing_record(file: &mut File, offset: u64, file_len: u64) -> Result<bool> {
    if file_len.saturating_sub(offset) <= HEADER_LEN as u64 {
        return Ok(true);
    }
    file.seek(SeekFrom::Start(offset + 4))
        .map_err(|_| Error::InvalidState("cannot seek segment tail"))?;
    let mut header_tail = [0; HEADER_LEN - 4];
    file.read_exact(&mut header_tail)
        .map_err(|_| Error::CorruptData("truncated segment header"))?;
    let stored_len = u32::from_le_bytes(header_tail[24..28].try_into().unwrap()) as u64;
    if (HEADER_LEN as u64)
        .checked_add(stored_len)
        .and_then(|length| offset.checked_add(length))
        == Some(file_len)
    {
        return Ok(true);
    }

    const SCAN_BYTES: usize = 8192;
    let mut chunk = [0; SCAN_BYTES];
    let mut combined = [0; SCAN_BYTES + 3];
    let mut carry = [0; 3];
    let mut carry_len = 0;
    let mut scan_offset = offset + 1;
    while scan_offset < file_len {
        let length = usize::try_from((file_len - scan_offset).min(SCAN_BYTES as u64))
            .map_err(|_| Error::CorruptData("segment tail exceeds addressable size"))?;
        file.seek(SeekFrom::Start(scan_offset))
            .and_then(|_| file.read_exact(&mut chunk[..length]))
            .map_err(|_| Error::InvalidState("cannot inspect segment tail"))?;
        combined[..carry_len].copy_from_slice(&carry[..carry_len]);
        combined[carry_len..carry_len + length].copy_from_slice(&chunk[..length]);
        let combined_len = carry_len + length;
        if combined[..combined_len]
            .windows(4)
            .any(|window| window == MAGIC.to_le_bytes())
        {
            return Ok(false);
        }
        carry_len = combined_len.min(carry.len());
        carry[..carry_len].copy_from_slice(&combined[combined_len - carry_len..combined_len]);
        scan_offset += length as u64;
    }
    Ok(true)
}
