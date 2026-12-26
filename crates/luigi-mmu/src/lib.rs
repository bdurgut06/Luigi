//! arm64 stage-1 page-table walker, ADR-009 address-space views, and the shared VM↔host protocol.
//!
//! `no_std`: shared by the host and the in-VM stub, so both agree exactly.

#![cfg_attr(not(test), no_std)]
#![forbid(unsafe_code)]

pub mod debug;
pub mod el0;
pub mod proto;
pub mod shootdown;
pub mod sys;
pub mod views;
pub mod walk;

pub use el0::*;
pub use proto::*;
pub use sys::*;
pub use views::*;
pub use walk::*;
