//! arm64 stage-1 page-table walker and permission computation.
//!
//! `no_std`: shared by the host and the in-VM stub, so both agree exactly.

#![cfg_attr(not(test), no_std)]
