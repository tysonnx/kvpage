use crate::error::{Error, Result};

const HASH_BITS: usize = 12;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MIN_MATCH: usize = 4;
pub const MAX_DECOMPRESSED_LEN: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressedBlock {
    pub bytes: Vec<u8>,
    pub compressed: bool,
}

pub fn compress(input: &[u8]) -> CompressedBlock {
    if input.len() < MIN_MATCH {
        return CompressedBlock {
            bytes: input.to_vec(),
            compressed: false,
        };
    }

    let mut table = [usize::MAX; HASH_SIZE];
    let mut encoded = Vec::with_capacity(input.len());
    let mut anchor = 0;
    let mut position = 0;

    while position + MIN_MATCH <= input.len() {
        let hash = hash_sequence(&input[position..position + MIN_MATCH]);
        let candidate = table[hash];
        table[hash] = position;

        if candidate == usize::MAX
            || position - candidate > u16::MAX as usize
            || input[candidate..candidate + MIN_MATCH] != input[position..position + MIN_MATCH]
        {
            position += 1;
            continue;
        }

        let mut match_len = MIN_MATCH;
        while position + match_len < input.len()
            && input[candidate + match_len] == input[position + match_len]
        {
            match_len += 1;
        }

        emit_sequence(
            &mut encoded,
            &input[anchor..position],
            position - candidate,
            match_len,
        );

        let end = position + match_len;
        position += 1;
        while position + MIN_MATCH <= end {
            let hash = hash_sequence(&input[position..position + MIN_MATCH]);
            table[hash] = position;
            position += 1;
        }
        position = end;
        anchor = end;
    }

    emit_last_literals(&mut encoded, &input[anchor..]);
    if encoded.len().saturating_mul(10) >= input.len().saturating_mul(9) {
        CompressedBlock {
            bytes: input.to_vec(),
            compressed: false,
        }
    } else {
        CompressedBlock {
            bytes: encoded,
            compressed: true,
        }
    }
}

pub fn decompress(input: &[u8], raw_len: usize) -> Result<Vec<u8>> {
    if raw_len > MAX_DECOMPRESSED_LEN {
        return Err(Error::CorruptData("decoded block exceeds size limit"));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(raw_len)
        .map_err(|_| Error::OutOfMemory)?;
    let mut cursor = 0;

    while cursor < input.len() {
        let token = input[cursor];
        cursor += 1;

        let literal_len = read_length(input, &mut cursor, usize::from(token >> 4))?;
        let literal_end = cursor
            .checked_add(literal_len)
            .ok_or(Error::CorruptData("literal length overflow"))?;
        if literal_end > input.len() || output.len().saturating_add(literal_len) > raw_len {
            return Err(Error::CorruptData("literal exceeds block bounds"));
        }
        output.extend_from_slice(&input[cursor..literal_end]);
        cursor = literal_end;

        if cursor == input.len() {
            break;
        }
        if cursor + 2 > input.len() {
            return Err(Error::CorruptData("truncated match offset"));
        }
        let offset = usize::from(u16::from_le_bytes([input[cursor], input[cursor + 1]]));
        cursor += 2;
        if offset == 0 || offset > output.len() {
            return Err(Error::CorruptData("invalid match offset"));
        }

        let match_len = read_length(input, &mut cursor, usize::from(token & 0x0f))?
            .checked_add(MIN_MATCH)
            .ok_or(Error::CorruptData("match length overflow"))?;
        if output.len().saturating_add(match_len) > raw_len {
            return Err(Error::CorruptData("match exceeds output bounds"));
        }
        for _ in 0..match_len {
            let byte = output[output.len() - offset];
            output.push(byte);
        }
    }

    if output.len() != raw_len {
        return Err(Error::CorruptData("decoded length mismatch"));
    }
    Ok(output)
}

fn hash_sequence(sequence: &[u8]) -> usize {
    let value = u32::from_le_bytes([sequence[0], sequence[1], sequence[2], sequence[3]]);
    ((value.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize) & (HASH_SIZE - 1)
}

fn emit_sequence(output: &mut Vec<u8>, literals: &[u8], offset: usize, match_len: usize) {
    let literal_nibble = literals.len().min(15);
    let match_nibble = (match_len - MIN_MATCH).min(15);
    output.push(((literal_nibble as u8) << 4) | match_nibble as u8);
    if literals.len() >= 15 {
        emit_length(output, literals.len() - 15);
    }
    output.extend_from_slice(literals);
    output.extend_from_slice(&(offset as u16).to_le_bytes());
    let encoded_match_len = match_len - MIN_MATCH;
    if encoded_match_len >= 15 {
        emit_length(output, encoded_match_len - 15);
    }
}

fn emit_last_literals(output: &mut Vec<u8>, literals: &[u8]) {
    let literal_nibble = literals.len().min(15);
    output.push((literal_nibble as u8) << 4);
    if literals.len() >= 15 {
        emit_length(output, literals.len() - 15);
    }
    output.extend_from_slice(literals);
}

fn emit_length(output: &mut Vec<u8>, extra: usize) {
    let mut remaining = extra;
    while remaining >= 255 {
        output.push(255);
        remaining -= 255;
    }
    output.push(remaining as u8);
}

fn read_length(input: &[u8], cursor: &mut usize, nibble: usize) -> Result<usize> {
    if nibble < 15 {
        return Ok(nibble);
    }
    let mut length = 15_usize;
    loop {
        let byte = *input
            .get(*cursor)
            .ok_or(Error::CorruptData("truncated extended length"))?;
        *cursor += 1;
        length = length
            .checked_add(usize::from(byte))
            .ok_or(Error::CorruptData("extended length overflow"))?;
        if byte != 255 {
            return Ok(length);
        }
    }
}
