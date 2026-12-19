//! Standalone runner for bare-metal arm64 test images without QEMU (minimal UART, timer and GIC stub).

use std::process::ExitCode;

fn main() -> ExitCode {
    eprintln!("luigi-harness: not implemented yet (roadmap M4)");
    ExitCode::FAILURE
}
