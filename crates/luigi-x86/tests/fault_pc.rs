//! Fault sites in a superblock keep the guest PC of the instruction and the state before it.

use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};
use luigi_helpers::recovery::{self, Item, Source};
use luigi_ir::{AlignCheck, Builder, GuestReg, Ordering, Type};

#[test]
fn load_in_the_middle_reports_its_guest_pc_after_writes() {
    let mut b = Builder::new(0x1000);
    b.set_current_pc(0x1000);
    let one = b.i64(0x11);
    b.set_reg(GuestReg::X(0), one);
    let two = b.i64(0x22);
    let flags = b.sub_flags(two, one);
    b.set_flags(flags);
    b.set_current_pc(0x1004);
    let addr = b.get_reg(GuestReg::X(1));
    let v = b.load(Type::I64, addr, Ordering::Plain);
    b.set_reg(GuestReg::X(2), v);
    b.set_current_pc(0x1008);
    b.set_reg(GuestReg::X(0), v);
    b.exit_direct(0x100c);
    let region = b.finish();
    luigi_ir::verify(&region).unwrap();
    let c = luigi_x86::compile(
        &region,
        &luigi_x86::Config {
            mem_mode: luigi_x86::MemMode::Flat64,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(c.fault_sites.len(), 1);
    let site = c.fault_sites[0];
    assert_eq!(site.guest_pc, 0x1004);

    let mut dec = Decoder::with_ip(64, &c.code[..c.text_size], 0, DecoderOptions::NONE);
    let mut fmt = IntelFormatter::new();
    let mut before = Vec::new();
    let mut at_fault = String::new();
    while dec.can_decode() {
        let i = dec.decode();
        let mut s = String::new();
        fmt.format(&i, &mut s);
        let ip = i.ip() as usize;
        if ip < site.rip_offset {
            before.push(s.clone());
        }
        if ip == site.rip_offset {
            at_fault = s;
        }
    }
    // The flags are still current at the end of the block, so they are in the context block before the load. `x0` is
    // written again after it, so its value at the load is in the recovery record.
    assert!(
        before.iter().any(|s| s.contains("[r15+108h]")),
        "flag store before fault: {before:#?}"
    );
    assert!(
        !before.iter().any(|s| s.contains("[r15],")),
        "x0 is overwritten: {before:#?}"
    );
    assert!(site.recovery as usize >= c.text_size);
    let mut record = c.code[site.recovery as usize..].iter().copied();
    let mut items = Vec::new();
    recovery::decode(|| record.next().unwrap(), |item| items.push(item));
    assert_eq!(
        items,
        [Item::Reg {
            reg: 0,
            value: Source::Imm(0x11)
        }]
    );
    assert!(at_fault.contains("mov"), "faulting instruction: {at_fault}");
}

#[test]
fn checks_trap_through_their_own_fault_entries() {
    let mut b = Builder::new(0x1000);
    b.set_current_pc(0x1000);
    let sp = b.get_reg(GuestReg::Sp);
    b.check_align(sp, AlignCheck::Sp);
    b.check_align(sp, AlignCheck::Data { size: 8, write: true });
    let v = b.i64(0);
    b.store(sp, v, Ordering::Plain);
    b.exit_direct(0x1004);
    let region = b.finish();
    luigi_ir::verify(&region).unwrap();
    let config = |mem_mode| luigi_x86::Config {
        mem_mode,
        ..Default::default()
    };

    let c = luigi_x86::compile(&region, &config(luigi_x86::MemMode::KernelView)).unwrap();
    // EL1 code in the low half stores through the software TLB, so all three sites are cold stubs, in code order.
    let kinds: Vec<_> = c
        .fault_sites
        .iter()
        .map(|s| (s.atomic_op, s.size, s.is_write))
        .collect();
    assert_eq!(kinds, [(9, 16, false), (8, 8, true), (0, 8, true)]);
    assert!(c.fault_sites.iter().all(|s| s.guest_pc == 0x1000));

    // Hosted mode has nothing that could take the fault.
    let c = luigi_x86::compile(&region, &config(luigi_x86::MemMode::Hosted32)).unwrap();
    assert!(c.fault_sites.is_empty());
}
