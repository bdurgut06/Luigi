//! Minimal ELF64 x86-64 `PT_LOAD` loader for the embedded `luigi-stub` image.

const PT_LOAD: u32 = 1;
pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;

#[derive(Debug)]
pub struct Segment<'a> {
    pub vaddr: u64,
    pub memsz: u64,
    pub flags: u32,
    pub data: &'a [u8],
}

#[derive(Debug)]
pub struct Elf<'a> {
    pub entry: u64,
    pub segments: Vec<Segment<'a>>,
}

fn read_u16(b: &[u8], off: usize) -> Result<u16, String> {
    let slice = b.get(off..off + 2).ok_or("truncated ELF")?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(b: &[u8], off: usize) -> Result<u32, String> {
    let slice = b.get(off..off + 4).ok_or("truncated ELF")?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64(b: &[u8], off: usize) -> Result<u64, String> {
    let slice = b.get(off..off + 8).ok_or("truncated ELF")?;
    Ok(u64::from_le_bytes(slice.try_into().unwrap()))
}

pub fn parse(bytes: &[u8]) -> Result<Elf<'_>, String> {
    if bytes.len() < 64 || &bytes[..4] != b"\x7fELF" {
        return Err("not an ELF file".into());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("expected 64-bit little-endian ELF".into());
    }
    if read_u16(bytes, 18)? != 62 {
        return Err("expected EM_X86_64 ELF".into());
    }
    let entry = read_u64(bytes, 24)?;
    let phoff = read_u64(bytes, 32)? as usize;
    let phentsize = read_u16(bytes, 54)? as usize;
    let phnum = read_u16(bytes, 56)? as usize;

    let mut segments = Vec::new();
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        if read_u32(bytes, off)? != PT_LOAD {
            continue;
        }
        let flags = read_u32(bytes, off + 4)?;
        let file_off = read_u64(bytes, off + 8)? as usize;
        let vaddr = read_u64(bytes, off + 16)?;
        let filesz = read_u64(bytes, off + 32)? as usize;
        let memsz = read_u64(bytes, off + 40)?;
        let data = bytes
            .get(file_off..file_off + filesz)
            .ok_or("segment extends past EOF")?;
        segments.push(Segment {
            vaddr,
            memsz,
            flags,
            data,
        });
    }
    Ok(Elf { entry, segments })
}
