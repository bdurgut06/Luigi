//! A minimal client for the GDB remote serial protocol, so that `snapshot-test` needs no gdb with arm64 support.

use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use crate::Result;

const REPLY_TIMEOUT: Duration = Duration::from_secs(30);

/// Offset of the PC in a `g` reply: x0-x30 and SP come first, each as 16 hex digits.
const PC_OFFSET: usize = 32 * 16;

fn checksum(data: &[u8]) -> u8 {
    data.iter().fold(0, |sum, &byte| sum.wrapping_add(byte))
}

fn encode_packet(data: &str) -> String {
    format!("${data}#{:02x}", checksum(data.as_bytes()))
}

/// Decodes the first packet in `buffer`, skipping acknowledgements: its data and the bytes it used.
/// `None` until the packet is complete. The replies read here use neither escapes nor run-length encoding.
fn decode_packet(buffer: &[u8]) -> Result<Option<(String, usize)>> {
    let Some(start) = buffer.iter().position(|&b| b != b'+') else {
        return Ok(None);
    };
    let bad = || format!("bad gdb packet: {:?}", String::from_utf8_lossy(buffer));
    if buffer[start] != b'$' {
        return Err(bad());
    }
    let Some(length) = buffer[start + 1..].iter().position(|&b| b == b'#') else {
        return Ok(None);
    };
    let data = &buffer[start + 1..start + 1 + length];
    let end = start + length + 4;
    let Some(digits) = buffer.get(end - 2..end) else {
        return Ok(None);
    };
    let digits = std::str::from_utf8(digits).map_err(|_| bad())?;
    if u8::from_str_radix(digits, 16) != Ok(checksum(data)) {
        return Err(bad());
    }
    let data = String::from_utf8(data.to_vec()).map_err(|_| bad())?;
    Ok(Some((data, end)))
}

/// A little-endian register or memory value as sent by the stub.
fn parse_le_hex(hex: &str) -> Option<u64> {
    if hex.is_empty() || hex.len() > 16 || !hex.len().is_multiple_of(2) || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let value = u64::from_str_radix(hex, 16).ok()?;
    Some(value.swap_bytes() >> (64 - 4 * hex.len()))
}

pub struct Gdb {
    stream: UnixStream,
    buffer: Vec<u8>,
}

impl Gdb {
    pub fn new(stream: UnixStream) -> Result<Self> {
        stream
            .set_read_timeout(Some(REPLY_TIMEOUT))
            .and_then(|()| stream.set_write_timeout(Some(REPLY_TIMEOUT)))
            .map_err(|e| format!("cannot set gdb socket timeouts: {e}"))?;
        Ok(Self {
            stream,
            buffer: Vec::new(),
        })
    }

    fn request(&mut self, data: &str) -> Result<String> {
        let fail = |e: String| format!("gdb `{data}`: {e}");
        self.stream
            .write_all(encode_packet(data).as_bytes())
            .map_err(|e| fail(e.to_string()))?;
        loop {
            if let Some((reply, used)) = decode_packet(&self.buffer).map_err(fail)? {
                self.buffer.drain(..used);
                self.stream.write_all(b"+").map_err(|e| fail(e.to_string()))?;
                return Ok(reply);
            }
            let mut chunk = [0u8; 4096];
            match self.stream.read(&mut chunk) {
                Ok(0) => return Err(fail("QEMU closed the gdb socket".into())),
                Ok(n) => self.buffer.extend_from_slice(&chunk[..n]),
                Err(e) => return Err(fail(format!("no reply within {REPLY_TIMEOUT:?}: {e}"))),
            }
        }
    }

    fn expect_ok(&mut self, data: &str) -> Result {
        match self.request(data)?.as_str() {
            "OK" => Ok(()),
            reply => Err(format!("gdb `{data}` replied `{reply}`")),
        }
    }

    /// Sends a request that is answered when the guest stops, and checks that it stopped with SIGTRAP.
    fn expect_trap(&mut self, data: &str) -> Result {
        let reply = self.request(data)?;
        if reply.starts_with("T05") || reply == "S05" {
            Ok(())
        } else {
            Err(format!("gdb `{data}`: expected a trap, got `{reply}`"))
        }
    }

    pub fn halt_reason(&mut self) -> Result {
        self.expect_trap("?")
    }

    pub fn pc(&mut self) -> Result<u64> {
        let registers = self.request("g")?;
        registers
            .get(PC_OFFSET..PC_OFFSET + 16)
            .and_then(parse_le_hex)
            .ok_or_else(|| format!("no PC in the `g` reply `{registers}`"))
    }

    pub fn set_pc(&mut self, pc: u64) -> Result {
        self.expect_ok(&format!("P20={:016x}", pc.swap_bytes()))
    }

    pub fn read_u32(&mut self, address: u64) -> Result<u32> {
        let reply = self.request(&format!("m{address:x},4"))?;
        parse_le_hex(&reply)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("cannot read the instruction at {address:#x}: `{reply}`"))
    }

    pub fn step(&mut self) -> Result {
        self.expect_trap("s")
    }

    pub fn resume(&mut self) -> Result {
        self.expect_trap("c")
    }

    pub fn insert_breakpoint(&mut self, address: u64) -> Result {
        self.expect_ok(&format!("Z0,{address:x},4"))
    }

    pub fn remove_breakpoint(&mut self, address: u64) -> Result {
        self.expect_ok(&format!("z0,{address:x},4"))
    }

    pub fn insert_hw_breakpoint(&mut self, address: u64) -> Result {
        self.expect_ok(&format!("Z1,{address:x},4"))
    }

    pub fn remove_hw_breakpoint(&mut self, address: u64) -> Result {
        self.expect_ok(&format!("z1,{address:x},4"))
    }

    pub fn insert_read_watchpoint(&mut self, address: u64, len: u64) -> Result {
        self.expect_ok(&format!("Z3,{address:x},{len:x}"))
    }

    pub fn remove_read_watchpoint(&mut self, address: u64, len: u64) -> Result {
        self.expect_ok(&format!("z3,{address:x},{len:x}"))
    }

    /// Continues, and checks that the guest stopped because it read the watched `address`.
    pub fn resume_to_read_of(&mut self, address: u64) -> Result {
        let reply = self.request("c")?;
        if reply.starts_with("T05") && reply.contains(&format!("rwatch:{address:x};")) {
            Ok(())
        } else {
            Err(format!("expected a stop for a read of {address:#x}, got `{reply}`"))
        }
    }

    pub fn detach(mut self) -> Result {
        self.expect_ok("D")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_packets() {
        assert_eq!(encode_packet("?"), "$?#3f");
        assert_eq!(encode_packet("g"), "$g#67");
        assert_eq!(encode_packet("OK"), "$OK#9a");
    }

    #[test]
    fn decodes_packets_in_any_chunking() {
        let stream = b"++$T05thread:01;#07$OK#9a";
        for size in 0..19 {
            assert_eq!(decode_packet(&stream[..size]).unwrap(), None, "{size}");
        }
        let (data, used) = decode_packet(stream).unwrap().unwrap();
        assert_eq!(data, "T05thread:01;");
        assert_eq!(decode_packet(&stream[used..]).unwrap().unwrap(), ("OK".into(), 6));
    }

    #[test]
    fn rejects_bad_packets() {
        for bad in [&b"-"[..], b"$OK#00", b"$OK#zz", b"x$OK#9a"] {
            assert!(decode_packet(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn parses_little_endian_values() {
        assert_eq!(parse_le_hex("0000004000000000"), Some(0x4000_0000));
        assert_eq!(parse_le_hex("c0000058"), Some(0x5800_00c0));
        for bad in ["", "0", "E14", "xxxxxxxx", "000000000000000000"] {
            assert_eq!(parse_le_hex(bad), None, "{bad:?}");
        }
    }
}
