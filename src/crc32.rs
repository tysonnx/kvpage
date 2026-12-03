const fn make_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < 256 {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 1 {
                (value >> 1) ^ 0xedb8_8320
            } else {
                value >> 1
            };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

const TABLE: [u32; 256] = make_table();

pub fn crc32(bytes: &[u8]) -> u32 {
    crc32_parts(&[bytes])
}

pub fn crc32_parts(parts: &[&[u8]]) -> u32 {
    let mut checksum = !0_u32;
    for part in parts {
        for &byte in *part {
            let index = ((checksum ^ u32::from(byte)) & 0xff) as usize;
            checksum = (checksum >> 8) ^ TABLE[index];
        }
    }
    !checksum
}
