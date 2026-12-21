//! Minimal flattened device tree (FDT v17) generator for bare-metal / `kvm-unit-tests` images.

use crate::devices::{GICC_BASE, GICC_SIZE, GICD_BASE, GICD_SIZE, PL011_BASE, PL011_SIZE};

const FDT_MAGIC: u32 = 0xD00D_FEED;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_END: u32 = 9;

struct Builder {
    structs: Vec<u8>,
    strings: Vec<u8>,
}

impl Builder {
    fn new() -> Builder {
        Builder {
            structs: Vec::new(),
            strings: Vec::new(),
        }
    }

    fn push_u32(&mut self, v: u32) {
        self.structs.extend_from_slice(&v.to_be_bytes());
    }

    fn align4(&mut self) {
        while !self.structs.len().is_multiple_of(4) {
            self.structs.push(0);
        }
    }

    fn string_off(&mut self, name: &str) -> u32 {
        let needle = [name.as_bytes(), &[0]].concat();
        if let Some(pos) = self.strings.windows(needle.len()).position(|w| w == needle.as_slice()) {
            return pos as u32;
        }
        let off = self.strings.len() as u32;
        self.strings.extend_from_slice(&needle);
        off
    }

    fn begin(&mut self, name: &str) {
        self.push_u32(FDT_BEGIN_NODE);
        self.structs.extend_from_slice(name.as_bytes());
        self.structs.push(0);
        self.align4();
    }

    fn end(&mut self) {
        self.push_u32(FDT_END_NODE);
    }

    fn prop(&mut self, name: &str, data: &[u8]) {
        let nameoff = self.string_off(name);
        self.push_u32(FDT_PROP);
        self.push_u32(data.len() as u32);
        self.push_u32(nameoff);
        self.structs.extend_from_slice(data);
        self.align4();
    }

    fn prop_str(&mut self, name: &str, val: &str) {
        let mut b = val.as_bytes().to_vec();
        b.push(0);
        self.prop(name, &b);
    }

    fn prop_u32(&mut self, name: &str, val: u32) {
        self.prop(name, &val.to_be_bytes());
    }

    fn prop_cells(&mut self, name: &str, cells: &[u32]) {
        let mut b = Vec::with_capacity(cells.len() * 4);
        for &c in cells {
            b.extend_from_slice(&c.to_be_bytes());
        }
        self.prop(name, &b);
    }

    fn finish(mut self) -> Vec<u8> {
        self.push_u32(FDT_END);
        let hdr_size = 40u32;
        let rsv_size = 16u32; // empty memory reservation block terminator
        let off_mem_rsvmap = hdr_size;
        let off_dt_struct = hdr_size + rsv_size;
        let size_dt_struct = self.structs.len() as u32;
        let off_dt_strings = off_dt_struct + size_dt_struct;
        let size_dt_strings = self.strings.len() as u32;
        let totalsize = off_dt_strings + size_dt_strings;

        let mut out = Vec::with_capacity(totalsize as usize);
        for v in [
            FDT_MAGIC,
            totalsize,
            off_dt_struct,
            off_dt_strings,
            off_mem_rsvmap,
            17, // version
            16, // last_comp_version
            0,  // boot_cpuid_phys
            size_dt_strings,
            size_dt_struct,
        ] {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&self.structs);
        out.extend_from_slice(&self.strings);
        out
    }
}

/// Builds a minimal DTB describing a single-vCPU QEMU-`virt`-compatible layout.
pub fn build_minimal_fdt(ram_base: u64, ram_size: u64) -> Vec<u8> {
    let mut b = Builder::new();
    b.begin("");
    b.prop_str("compatible", "linux,dummy-virt");
    b.prop_u32("#address-cells", 2);
    b.prop_u32("#size-cells", 2);
    b.prop_u32("interrupt-parent", 1);

    // memory@ram_base
    b.begin(&format!("memory@{ram_base:x}"));
    b.prop_str("device_type", "memory");
    b.prop_cells(
        "reg",
        &[
            (ram_base >> 32) as u32,
            ram_base as u32,
            (ram_size >> 32) as u32,
            ram_size as u32,
        ],
    );
    b.end();

    // cpus
    b.begin("cpus");
    b.prop_u32("#address-cells", 1);
    b.prop_u32("#size-cells", 0);
    b.begin("cpu@0");
    b.prop_str("device_type", "cpu");
    b.prop_str("compatible", "arm,cortex-a53");
    b.prop_u32("reg", 0);
    b.prop_str("enable-method", "psci");
    b.end();
    b.end();

    // psci
    b.begin("psci");
    b.prop_str("compatible", "arm,psci-1.0");
    b.prop_str("method", "hvc");
    b.end();

    // intc (GICv2)
    b.begin(&format!("intc@{GICD_BASE:x}"));
    b.prop_str("compatible", "arm,cortex-a15-gic");
    b.prop_u32("#interrupt-cells", 3);
    b.prop("interrupt-controller", &[]);
    b.prop_u32("phandle", 1);
    b.prop_cells(
        "reg",
        &[
            (GICD_BASE >> 32) as u32,
            GICD_BASE as u32,
            (GICD_SIZE >> 32) as u32,
            GICD_SIZE as u32,
            (GICC_BASE >> 32) as u32,
            GICC_BASE as u32,
            (GICC_SIZE >> 32) as u32,
            GICC_SIZE as u32,
        ],
    );
    b.end();

    // timer (PPIs 30 physical, 27 virtual)
    b.begin("timer");
    b.prop_str("compatible", "arm,armv8-timer");
    b.prop_cells(
        "interrupts",
        &[
            1, 13, 0x104, // secure physical (PPI 29)
            1, 14, 0x104, // non-secure physical (PPI 30)
            1, 11, 0x104, // virtual (PPI 27)
            1, 10, 0x104, // hyp (PPI 26)
        ],
    );
    b.end();

    // pl011 UART
    b.begin(&format!("pl011@{PL011_BASE:x}"));
    b.prop_str("compatible", "arm,pl011");
    b.prop_cells(
        "reg",
        &[
            (PL011_BASE >> 32) as u32,
            PL011_BASE as u32,
            (PL011_SIZE >> 32) as u32,
            PL011_SIZE as u32,
        ],
    );
    b.prop_cells("interrupts", &[0, 1, 4]); // SPI 1 -> IRQ 33
    b.end();

    b.end(); // root
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fdt_header_is_valid() {
        let dtb = build_minimal_fdt(0x4000_0000, 256 << 20);
        assert!(dtb.len() > 64);
        let magic = u32::from_be_bytes([dtb[0], dtb[1], dtb[2], dtb[3]]);
        let totalsize = u32::from_be_bytes([dtb[4], dtb[5], dtb[6], dtb[7]]);
        let version = u32::from_be_bytes([dtb[20], dtb[21], dtb[22], dtb[23]]);
        assert_eq!(magic, FDT_MAGIC);
        assert_eq!(totalsize as usize, dtb.len());
        assert_eq!(version, 17);
        assert!(dtb.windows(9).any(|w| w == b"arm,pl011"));
        assert!(dtb.windows(16).any(|w| w == b"arm,armv8-timer\0"));
    }
}
