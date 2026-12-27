//! Luigi IR: types, builder, verifier, text format and reference interpreter.
//!
//! The IR is SSA. A [`Region`] (one translation unit) holds basic blocks with explicit terminators; every
//! instruction has at most one result, and NZCV flags are ordinary values of type [`Type::Flags`]. Regions are
//! acyclic: guest loops leave the region and re-enter through chaining. There are no phis yet: values that cross
//! blocks must dominate their uses. See `docs/translator.md` §2.

#![forbid(unsafe_code)]

mod inst;
pub mod interp;
mod region;
mod state;
pub mod text;
mod types;
mod verify;

pub use inst::{Block, Inst, InstData, Value};
pub use region::{Builder, Region};
pub use state::GuestState;
pub use types::{
    AlignCheck, AtomicOp, BinaryOp, Cond, ConstValue, ExceptionKind, ExtOp, FenceKind, GuestReg, IntCC, Ordering,
    PlainSysReg, Type, UnaryOp, mask, sign_extend,
};
pub use verify::{VerifyError, verify};

#[cfg(test)]
mod tests;
