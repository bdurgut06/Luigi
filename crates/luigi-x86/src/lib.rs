//! x86-64 backend: hand-written encoder, instruction selection, register allocation and code emission.

#![forbid(unsafe_code)]

pub mod abi;
pub mod asm;
mod codegen;

pub use codegen::{
    ALLOCATABLE, CodegenError, Compiled, Config, FaultSite, HELPER_INT, HostFeatures, MemMode, SCRATCH_SLOT_VA,
    SOFT_TLB_INT, compile, compile_owned,
};

#[cfg(test)]
mod asm_tests;
