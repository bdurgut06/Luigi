//! ARMv8-A CRC32/CRC32C, AES, PMULL, SHA1, and SHA256 pure-integer implementations.

use crate::FpState;

/// CRC32 / CRC32C.
/// `imm`: bits 1:0 = size (0=B, 1=H, 2=W, 3=X), bit 2 = castagnoli (`CRC32C`).
/// `a` = accumulator (`Wn`), `b` = data (`Wm`/`Xm`).
pub fn exec_crc32(imm: u32, a: u64, b: u64) -> u64 {
    let size = imm & 3;
    let castagnoli = (imm & 4) != 0;
    let poly: u32 = if castagnoli { 0x82F6_3B78 } else { 0xEDB8_8320 };
    let nbytes = 1usize << size;
    let mut crc = a as u32;
    let bytes = b.to_le_bytes();
    for &byte in &bytes[..nbytes] {
        crc ^= byte as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ poly;
            } else {
                crc >>= 1;
            }
        }
    }
    crc as u64
}

/// Polynomial multiply `a * b` in GF(2)[x] returning full 128-bit result (for `PMULL` 64-bit).
#[inline]
pub fn pmull64(a: u64, b: u64) -> u128 {
    let mut res = 0u128;
    let mut x = a as u128;
    let mut y = b;
    while y != 0 {
        if (y & 1) != 0 {
            res ^= x;
        }
        y >>= 1;
        x <<= 1;
    }
    res
}

/// Polynomial multiply `a * b` in GF(2)[x] for 8-bit inputs.
#[inline]
pub fn pmull8(a: u8, b: u8) -> u16 {
    let mut res = 0u16;
    let mut x = a as u16;
    let mut y = b;
    while y != 0 {
        if (y & 1) != 0 {
            res ^= x;
        }
        y >>= 1;
        x <<= 1;
    }
    res
}

// ---- AES (FIPS 197) ----

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76, 0xca, 0x82, 0xc9,
    0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f,
    0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15, 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07,
    0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3,
    0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58,
    0xcf, 0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3,
    0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f,
    0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73, 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88,
    0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac,
    0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a,
    0xae, 0x08, 0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70,
    0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1, 0xf8, 0x98, 0x11,
    0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf, 0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42,
    0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb, 0x7c, 0xe3, 0x39,
    0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb, 0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2,
    0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e, 0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76,
    0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25, 0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc,
    0x5d, 0x65, 0xb6, 0x92, 0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d,
    0x84, 0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06, 0xd0, 0x2c,
    0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b, 0x3a, 0x91, 0x11, 0x41, 0x4f,
    0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73, 0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85,
    0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e, 0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62,
    0x0e, 0xaa, 0x18, 0xbe, 0x1b, 0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd,
    0x5a, 0xf4, 0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f, 0x60,
    0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef, 0xa0, 0xe0, 0x3b, 0x4d,
    0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61, 0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6,
    0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

#[inline]
fn xtime(x: u8) -> u8 {
    let r = x << 1;
    if (x & 0x80) != 0 { r ^ 0x1B } else { r }
}

#[inline]
fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    p
}

/// ARMv8-A AES instructions: `op = 0: AESE, 1: AESD, 2: AESMC, 3: AESIMC`.
/// `imm`: bits 4:0 = rd, bits 9:5 = rn, bits 13:10 = op.
pub fn exec_aes(state: &mut FpState<'_>, imm: u32) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let op = (imm >> 10) & 0xF;
    let d = state.read_v(rd).to_le_bytes();
    let n = state.read_v(rn).to_le_bytes();
    let mut out = [0u8; 16];
    match op {
        0 => {
            // AESE: AddRoundKey -> ShiftRows -> SubBytes
            let mut s = [0u8; 16];
            for i in 0..16 {
                s[i] = d[i] ^ n[i];
            }
            const SR: [usize; 16] = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11];
            for i in 0..16 {
                out[i] = AES_SBOX[s[SR[i]] as usize];
            }
        }
        1 => {
            // AESD: AddRoundKey -> InvShiftRows -> InvSubBytes
            let mut s = [0u8; 16];
            for i in 0..16 {
                s[i] = d[i] ^ n[i];
            }
            const ISR: [usize; 16] = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3];
            for i in 0..16 {
                out[i] = AES_INV_SBOX[s[ISR[i]] as usize];
            }
        }
        2 => {
            // AESMC: MixColumns
            for c in 0..4 {
                let i = c * 4;
                let (s0, s1, s2, s3) = (n[i], n[i + 1], n[i + 2], n[i + 3]);
                out[i] = gmul(s0, 2) ^ gmul(s1, 3) ^ s2 ^ s3;
                out[i + 1] = s0 ^ gmul(s1, 2) ^ gmul(s2, 3) ^ s3;
                out[i + 2] = s0 ^ s1 ^ gmul(s2, 2) ^ gmul(s3, 3);
                out[i + 3] = gmul(s0, 3) ^ s1 ^ s2 ^ gmul(s3, 2);
            }
        }
        _ => {
            // AESIMC: InvMixColumns
            for c in 0..4 {
                let i = c * 4;
                let (s0, s1, s2, s3) = (n[i], n[i + 1], n[i + 2], n[i + 3]);
                out[i] = gmul(s0, 14) ^ gmul(s1, 11) ^ gmul(s2, 13) ^ gmul(s3, 9);
                out[i + 1] = gmul(s0, 9) ^ gmul(s1, 14) ^ gmul(s2, 11) ^ gmul(s3, 13);
                out[i + 2] = gmul(s0, 13) ^ gmul(s1, 9) ^ gmul(s2, 14) ^ gmul(s3, 11);
                out[i + 3] = gmul(s0, 11) ^ gmul(s1, 13) ^ gmul(s2, 9) ^ gmul(s3, 14);
            }
        }
    }
    state.write_v(rd, u128::from_le_bytes(out));
    0
}

// ---- SHA-1 ----

#[inline]
fn get_u32_lanes(v: u128) -> [u32; 4] {
    [v as u32, (v >> 32) as u32, (v >> 64) as u32, (v >> 96) as u32]
}

#[inline]
fn from_u32_lanes(l: [u32; 4]) -> u128 {
    (l[0] as u128) | ((l[1] as u128) << 32) | ((l[2] as u128) << 64) | ((l[3] as u128) << 96)
}

/// ARMv8-A SHA-1 instructions:
/// `op = 0: SHA1C, 1: SHA1P, 2: SHA1M, 3: SHA1SU0, 4: SHA1H, 5: SHA1SU1`.
/// `imm`: bits 4:0 = rd, bits 9:5 = rn, bits 14:10 = rm, bits 18:15 = op.
pub fn exec_sha1(state: &mut FpState<'_>, imm: u32) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let op = (imm >> 15) & 0xF;
    let mut x = get_u32_lanes(state.read_v(rd));
    let d = x;
    let mut y = state.read_v(rn) as u32;
    let w = get_u32_lanes(state.read_v(rm));
    match op {
        0 => {
            // SHA1C: choose
            for &wi in &w {
                let t = (x[1] & x[2]) ^ ((!x[1]) & x[3]);
                let tmp = y.wrapping_add(x[0].rotate_left(5)).wrapping_add(t).wrapping_add(wi);
                y = x[3];
                x[3] = x[2];
                x[2] = x[1].rotate_left(30);
                x[1] = x[0];
                x[0] = tmp;
            }
            state.write_v(rd, from_u32_lanes(x));
        }
        1 => {
            // SHA1P: parity
            for &wi in &w {
                let t = x[1] ^ x[2] ^ x[3];
                let tmp = y.wrapping_add(x[0].rotate_left(5)).wrapping_add(t).wrapping_add(wi);
                y = x[3];
                x[3] = x[2];
                x[2] = x[1].rotate_left(30);
                x[1] = x[0];
                x[0] = tmp;
            }
            state.write_v(rd, from_u32_lanes(x));
        }
        2 => {
            // SHA1M: majority
            for &wi in &w {
                let t = (x[1] & x[2]) ^ (x[1] & x[3]) ^ (x[2] & x[3]);
                let tmp = y.wrapping_add(x[0].rotate_left(5)).wrapping_add(t).wrapping_add(wi);
                y = x[3];
                x[3] = x[2];
                x[2] = x[1].rotate_left(30);
                x[1] = x[0];
                x[0] = tmp;
            }
            state.write_v(rd, from_u32_lanes(x));
        }
        3 => {
            // SHA1SU0: Arm ARM exact formula
            let n = get_u32_lanes(state.read_v(rn));
            let res = [
                d[0] ^ d[2] ^ w[0],
                d[1] ^ d[3] ^ w[1],
                d[2] ^ n[0] ^ w[2],
                d[3] ^ n[1] ^ w[3],
            ];
            state.write_v(rd, from_u32_lanes(res));
        }
        4 => {
            // SHA1H: fixed rotate
            state.write_s(rd, y.rotate_left(30));
        }
        _ => {
            // SHA1SU1
            let n = get_u32_lanes(state.read_v(rn));
            let t0 = (x[0] ^ n[1]).rotate_left(1);
            let t1 = (x[1] ^ n[2]).rotate_left(1);
            let t2 = (x[2] ^ n[3]).rotate_left(1);
            let t3 = (x[3] ^ t0).rotate_left(1);
            state.write_v(rd, from_u32_lanes([t0, t1, t2, t3]));
        }
    }
    0
}

// ---- SHA-256 ----

#[inline]
fn sha256_sigma0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}

#[inline]
fn sha256_sigma1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}

#[inline]
fn sha256_small_sigma0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

#[inline]
fn sha256_small_sigma1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

/// ARMv8-A SHA-256 instructions:
/// `op = 0: SHA256H, 1: SHA256H2, 2: SHA256SU0, 3: SHA256SU1`.
/// `imm`: bits 4:0 = rd, bits 9:5 = rn, bits 14:10 = rm, bits 18:15 = op.
pub fn exec_sha256(state: &mut FpState<'_>, imm: u32) -> u64 {
    let rd = (imm & 31) as usize;
    let rn = ((imm >> 5) & 31) as usize;
    let rm = ((imm >> 10) & 31) as usize;
    let op = (imm >> 15) & 0xF;
    let d = get_u32_lanes(state.read_v(rd));
    let n = get_u32_lanes(state.read_v(rn));
    let m = get_u32_lanes(state.read_v(rm));
    match op {
        0 | 1 => {
            // SHA256H (op=0) returns x (a..d), SHA256H2 (op=1) returns y (e..h).
            let (mut x, mut y) = if op == 0 { (d, n) } else { (n, d) };
            for &mi in &m {
                let chs = (y[0] & y[1]) ^ ((!y[0]) & y[2]);
                let maj = (x[0] & x[1]) ^ (x[0] & x[2]) ^ (x[1] & x[2]);
                let t = y[3]
                    .wrapping_add(sha256_sigma1(y[0]))
                    .wrapping_add(chs)
                    .wrapping_add(mi);
                let new_x0 = t.wrapping_add(sha256_sigma0(x[0])).wrapping_add(maj);
                let new_y0 = t.wrapping_add(x[3]);
                y[3] = y[2];
                y[2] = y[1];
                y[1] = y[0];
                y[0] = new_y0;
                x[3] = x[2];
                x[2] = x[1];
                x[1] = x[0];
                x[0] = new_x0;
            }
            let out = if op == 0 { x } else { y };
            state.write_v(rd, from_u32_lanes(out));
        }
        2 => {
            // SHA256SU0
            let w0 = d[0].wrapping_add(sha256_small_sigma0(d[1]));
            let w1 = d[1].wrapping_add(sha256_small_sigma0(d[2]));
            let w2 = d[2].wrapping_add(sha256_small_sigma0(d[3]));
            let w3 = d[3].wrapping_add(sha256_small_sigma0(n[0]));
            state.write_v(rd, from_u32_lanes([w0, w1, w2, w3]));
        }
        _ => {
            // SHA256SU1: T0 = m[0]:n[3]:n[2]:n[1], T1 = d[1]:d[0]:m[3]:m[2]
            let r0 = d[0].wrapping_add(n[1]).wrapping_add(sha256_small_sigma1(m[2]));
            let r1 = d[1].wrapping_add(n[2]).wrapping_add(sha256_small_sigma1(m[3]));
            let r2 = d[2].wrapping_add(n[3]).wrapping_add(sha256_small_sigma1(r0));
            let r3 = d[3].wrapping_add(m[0]).wrapping_add(sha256_small_sigma1(r1));
            state.write_v(rd, from_u32_lanes([r0, r1, r2, r3]));
        }
    }
    0
}
