//! `LUIGI_DUMP=file.ir [LUIGI_REGS=n] cargo test -p luigi-x86 --test dump -- --nocapture` prints the code
//! generated for an IR region.

use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};

#[test]
fn dump() {
    let Ok(path) = std::env::var("LUIGI_DUMP") else { return };
    let text = std::fs::read_to_string(path).unwrap();
    let region = luigi_ir::text::parse(&text).unwrap();
    let max_regs = std::env::var("LUIGI_REGS").map_or(10, |s| s.parse().unwrap());
    let c = luigi_x86::compile(
        &region,
        &luigi_x86::Config {
            max_regs,
            ..Default::default()
        },
    )
    .unwrap();
    let mut dec = Decoder::with_ip(64, &c.code, 0, DecoderOptions::NONE);
    let mut fmt = IntelFormatter::new();
    while dec.can_decode() {
        let i = dec.decode();
        let mut s = String::new();
        fmt.format(&i, &mut s);
        println!("{:4x}: {s}", i.ip());
    }
}
