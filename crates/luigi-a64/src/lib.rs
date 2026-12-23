//! A64 instruction decoder and lifter (arm64 to Luigi IR).

#![forbid(unsafe_code)]

mod decode;
mod insn;
mod lift;

pub use decode::{decode, decode_bit_masks};
pub use insn::*;
pub use lift::{LiftConfig, MAX_SIDE_EXITS, PAGE_SIZE, lift_block, lift_block_relocatable, lift_block_with};
