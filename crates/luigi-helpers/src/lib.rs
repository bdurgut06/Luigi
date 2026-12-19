//! Helper routines called from translated code (rare FP/crypto ops, etc.).
//!
//! `no_std`: shared by the host and the in-VM stub.

#![cfg_attr(not(test), no_std)]
