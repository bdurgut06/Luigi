//! Just enough ELF64 to load a statically linked little-endian AArch64 executable.

pub struct Segment {
    pub vaddr: u64,
    pub data: Vec<u8>,
    /// Bytes in memory (the rest past `data` is zero).
    pub memsz: u64,
}

pub struct Image {
    pub entry: u64,
    pub segments: Vec<Segment>,
}

const EM_AARCH64: u16 = 183;
const PT_LOAD: u32 = 1;

fn u16_at(b: &[u8], off: usize) -> Result<u16, String> {
    b.get(off..off + 2)
        .map(|s| u16::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "truncated ELF".into())
}

fn u32_at(b: &[u8], off: usize) -> Result<u32, String> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "truncated ELF".into())
}

fn u64_at(b: &[u8], off: usize) -> Result<u64, String> {
    b.get(off..off + 8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "truncated ELF".into())
}

pub fn parse(b: &[u8]) -> Result<Image, String> {
    if b.get(..4) != Some(b"\x7fELF") {
        return Err("not an ELF file".into());
    }
    if b[4] != 2 || b[5] != 1 {
        return Err("not a little-endian ELF64 file".into());
    }
    if u16_at(b, 18)? != EM_AARCH64 {
        return Err("not an AArch64 executable".into());
    }
    let entry = u64_at(b, 24)?;
    let phoff = u64_at(b, 32)? as usize;
    let phentsize = u16_at(b, 54)? as usize;
    let phnum = u16_at(b, 56)? as usize;
    let mut segments = Vec::new();
    for i in 0..phnum {
        let ph = phoff + i * phentsize;
        if u32_at(b, ph)? != PT_LOAD {
            continue;
        }
        let offset = u64_at(b, ph + 8)? as usize;
        let vaddr = u64_at(b, ph + 16)?;
        let filesz = u64_at(b, ph + 32)? as usize;
        let memsz = u64_at(b, ph + 40)?;
        let data = b
            .get(offset..offset + filesz)
            .ok_or("segment outside the file")?
            .to_vec();
        segments.push(Segment { vaddr, data, memsz });
    }
    Ok(Image { entry, segments })
}
