//! Minimal M4 bare-metal device models: PL011 UART, GICv2/GICv3 stub, and PSCI + harness HVC handler.

use std::collections::VecDeque;
use std::io::Write;
use std::time::{Duration, Instant};

use luigi_jit::Context;
use luigi_mmu::proto::sysreg;
use luigi_vmm::DeviceHandler;

/// Standard QEMU `virt` peripheral bases.
pub const GICD_BASE: u64 = 0x0800_0000;
pub const GICD_SIZE: u64 = 0x1_0000;
pub const GICC_BASE: u64 = 0x0801_0000;
pub const GICC_SIZE: u64 = 0x1_0000;
pub const GICR_BASE: u64 = 0x080A_0000;
pub const GICR_SIZE: u64 = 0x2_0000;
pub const PL011_BASE: u64 = 0x0900_0000;
pub const PL011_SIZE: u64 = 0x1000;

/// Interrupt IDs matching QEMU `virt`.
pub const IRQ_VTIMER: usize = 27;
pub const IRQ_PTIMER: usize = 30;
pub const IRQ_UART0: usize = 33;

// Harness HVC calls (same as M2 hosted mode).
pub const HVC_EXIT: u64 = 0;
pub const HVC_PUTCHAR: u64 = 1;
pub const HVC_TIME_NS: u64 = 2;

// PSCI function IDs.
pub const PSCI_VERSION: u64 = 0x8400_0000;
pub const PSCI_SYSTEM_OFF: u64 = 0x8400_0008;
pub const PSCI_SYSTEM_RESET: u64 = 0x8400_0009;
pub const PSCI_CPU_ON_64: u64 = 0xC400_0003;

// GICv3 ICC sysreg encodings.
const ICC_SRE_EL1: u16 = sysreg::enc(3, 0, 12, 12, 5);
const ICC_PMR_EL1: u16 = sysreg::enc(3, 0, 4, 6, 0);
const ICC_IGRPEN1_EL1: u16 = sysreg::enc(3, 0, 12, 12, 7);
const ICC_IAR1_EL1: u16 = sysreg::enc(3, 0, 12, 12, 0);
const ICC_EOIR1_EL1: u16 = sysreg::enc(3, 0, 12, 12, 1);
const ICC_SGI1R_EL1: u16 = sysreg::enc(3, 0, 12, 11, 5);

/// Minimal ARM PrimeCell PL011 UART.
pub struct Pl011 {
    output: Vec<u8>,
    stdout: bool,
    rx: VecDeque<u8>,
    ibrd: u32,
    fbrd: u32,
    lcr_h: u32,
    cr: u32,
    imsc: u32,
    ris: u32,
}

impl Pl011 {
    pub fn new(stdout: bool) -> Pl011 {
        Pl011 {
            output: Vec::new(),
            stdout,
            rx: VecDeque::new(),
            ibrd: 0,
            fbrd: 0,
            lcr_h: 0,
            cr: 0x0300, // TXE | RXE
            imsc: 0,
            ris: 0,
        }
    }

    pub fn push_byte(&mut self, b: u8) {
        self.output.push(b);
        if self.stdout {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(&[b]);
            if b == b'\n' {
                let _ = out.flush();
            }
        }
    }

    pub fn output(&self) -> &[u8] {
        &self.output
    }

    pub fn irq_asserted(&self) -> bool {
        (self.ris & self.imsc) != 0
    }

    pub fn read(&mut self, off: u64) -> u64 {
        match off {
            0x000 => {
                // UARTDR
                let b = self.rx.pop_front().unwrap_or(0) as u64;
                if self.rx.is_empty() {
                    self.ris &= !(1 << 4); // RXRIS
                }
                b
            }
            0x018 => {
                // UARTFR: TXFE (bit 7), RXFE (bit 4)
                let mut fr = 1 << 7;
                if self.rx.is_empty() {
                    fr |= 1 << 4;
                }
                fr
            }
            0x024 => self.ibrd as u64,
            0x028 => self.fbrd as u64,
            0x02C => self.lcr_h as u64,
            0x030 => self.cr as u64,
            0x038 => self.imsc as u64,
            0x03C => self.ris as u64,
            0x040 => (self.ris & self.imsc) as u64, // UARTMIS
            // PrimeCell PL011 PeriphID / PCellID.
            0xFE0 => 0x11,
            0xFE4 => 0x10,
            0xFE8 => 0x14,
            0xFEC => 0x00,
            0xFF0 => 0x0D,
            0xFF4 => 0xF0,
            0xFF8 => 0x05,
            0xFFC => 0xB1,
            _ => 0,
        }
    }

    pub fn write(&mut self, off: u64, val: u64) {
        match off {
            0x000 => {
                self.push_byte((val & 0xFF) as u8);
                self.ris |= 1 << 5; // TXRIS
            }
            0x024 => self.ibrd = val as u32,
            0x028 => self.fbrd = val as u32,
            0x02C => self.lcr_h = val as u32,
            0x030 => self.cr = val as u32,
            0x038 => self.imsc = val as u32,
            0x044 => self.ris &= !(val as u32), // UARTICR
            _ => {}
        }
    }
}

/// Minimal single-vCPU GICv2 MMIO + GICv3 `ICC_*` stub (64 interrupts: SGIs 0..15, PPIs 16..31, SPIs 32..63).
pub struct GicStub {
    pub gicd_ctlr: u32,
    pub gicc_ctlr: u32,
    pub gicc_pmr: u32,
    pub icc_grp1_en: u32,
    pub enabled: u64,
    pub pending: u64,
    pub active: u64,
    pub timer_level: u64,
    pub uart_level: bool,
    pub prio: [u8; 64],
}

impl Default for GicStub {
    fn default() -> GicStub {
        GicStub {
            gicd_ctlr: 0,
            gicc_ctlr: 0,
            gicc_pmr: 0xFF,
            icc_grp1_en: 0,
            enabled: 0,
            pending: 0,
            active: 0,
            timer_level: 0,
            uart_level: false,
            prio: [0xA0; 64],
        }
    }
}

impl GicStub {
    fn effective_pending(&self) -> u64 {
        let mut p = self.pending;
        if (self.timer_level & 1) != 0 {
            p |= 1u64 << IRQ_VTIMER;
        }
        if (self.timer_level & 2) != 0 {
            p |= 1u64 << IRQ_PTIMER;
        }
        if self.uart_level {
            p |= 1u64 << IRQ_UART0;
        }
        p
    }

    pub fn irq_asserted(&self) -> bool {
        if (self.gicd_ctlr & 1) == 0 || ((self.gicc_ctlr & 1) == 0 && self.icc_grp1_en == 0) {
            return false;
        }
        (self.effective_pending() & self.enabled & !self.active) != 0
    }

    fn acknowledge(&mut self) -> u64 {
        if (self.gicd_ctlr & 1) == 0 || ((self.gicc_ctlr & 1) == 0 && self.icc_grp1_en == 0) {
            return 1023;
        }
        let candidates = self.effective_pending() & self.enabled & !self.active;
        if candidates == 0 {
            return 1023;
        }
        let irq = candidates.trailing_zeros() as usize;
        if irq < 16 {
            self.pending &= !(1u64 << irq); // Clear edge-triggered SGI on ack.
        }
        self.active |= 1u64 << irq;
        irq as u64
    }

    fn eoi(&mut self, irq: u64) {
        if irq < 64 {
            self.active &= !(1u64 << irq);
            self.pending &= !(1u64 << irq);
        }
    }

    pub fn read_gicd(&self, off: u64) -> u64 {
        match off {
            0x000 => self.gicd_ctlr as u64,
            0x004 => 0x0000_0001, // GICD_TYPER: ITLinesNumber = 1 (64 IRQs)
            0x008 => 0x0102_043B, // GICD_IIDR
            0x100 => self.enabled as u32 as u64,
            0x104 => self.enabled >> 32,
            0x180 => self.enabled as u32 as u64,
            0x184 => self.enabled >> 32,
            0x200 => self.effective_pending() as u32 as u64,
            0x204 => self.effective_pending() >> 32,
            0x280 => self.effective_pending() as u32 as u64,
            0x284 => self.effective_pending() >> 32,
            0x400..0x440 => {
                let idx = (off - 0x400) as usize;
                let mut v = 0u32;
                for i in 0..4 {
                    if idx + i < 64 {
                        v |= (self.prio[idx + i] as u32) << (i * 8);
                    }
                }
                v as u64
            }
            0x800..0x840 => 0x0101_0101, // target CPU 0
            _ => 0,
        }
    }

    pub fn write_gicd(&mut self, off: u64, val: u64) {
        match off {
            0x000 => self.gicd_ctlr = val as u32,
            0x100 => self.enabled |= val as u32 as u64,
            0x104 => self.enabled |= (val as u32 as u64) << 32,
            0x180 => self.enabled &= !(val as u32 as u64),
            0x184 => self.enabled &= !((val as u32 as u64) << 32),
            0x200 => self.pending |= val as u32 as u64,
            0x204 => self.pending |= (val as u32 as u64) << 32,
            0x280 => self.pending &= !(val as u32 as u64),
            0x284 => self.pending &= !((val as u32 as u64) << 32),
            0x400..0x440 => {
                let idx = (off - 0x400) as usize;
                for i in 0..4 {
                    if idx + i < 64 {
                        self.prio[idx + i] = ((val >> (i * 8)) & 0xFF) as u8;
                    }
                }
            }
            0xF00 => {
                // GICD_SGIR
                let intid = (val & 0xF) as usize;
                self.pending |= 1u64 << intid;
            }
            _ => {}
        }
    }

    pub fn read_gicc(&mut self, off: u64) -> u64 {
        match off {
            0x000 => self.gicc_ctlr as u64,
            0x004 => self.gicc_pmr as u64,
            0x00C => self.acknowledge(),
            _ => 0,
        }
    }

    pub fn write_gicc(&mut self, off: u64, val: u64) {
        match off {
            0x000 => self.gicc_ctlr = val as u32,
            0x004 => self.gicc_pmr = (val & 0xFF) as u32,
            0x010 => self.eoi(val & 0x3FF),
            _ => {}
        }
    }

    pub fn read_sysreg(&mut self, reg: u16) -> u64 {
        match reg {
            ICC_SRE_EL1 => 0x7, // SRE | DFB | DIB
            ICC_PMR_EL1 => self.gicc_pmr as u64,
            ICC_IGRPEN1_EL1 => self.icc_grp1_en as u64,
            ICC_IAR1_EL1 => self.acknowledge(),
            _ => 0,
        }
    }

    pub fn write_sysreg(&mut self, reg: u16, val: u64) {
        match reg {
            ICC_PMR_EL1 => self.gicc_pmr = (val & 0xFF) as u32,
            ICC_IGRPEN1_EL1 => self.icc_grp1_en = (val & 1) as u32,
            ICC_EOIR1_EL1 => self.eoi(val & 0xFFFFFF),
            ICC_SGI1R_EL1 => {
                let intid = ((val >> 24) & 0xF) as usize;
                self.pending |= 1u64 << intid;
            }
            _ => {}
        }
    }
}

/// Complete M4 harness device set (PL011 UART, GIC stub, PSCI + hosted HVC calls).
pub struct HarnessDevices {
    pub uart: Pl011,
    pub gic: GicStub,
    pub start: Instant,
    pub exit_code: Option<u64>,
}

impl HarnessDevices {
    pub fn new(uart_to_stdout: bool) -> HarnessDevices {
        HarnessDevices {
            uart: Pl011::new(uart_to_stdout),
            gic: GicStub::default(),
            start: Instant::now(),
            exit_code: None,
        }
    }

    fn handle_hvc_or_smc(&mut self, ctx: &mut Context) -> bool {
        let fn_id = ctx.regs[0];
        match fn_id {
            PSCI_VERSION => ctx.regs[0] = 0x0002_0000,
            PSCI_CPU_ON_64 => ctx.regs[0] = (-1i64) as u64,
            PSCI_SYSTEM_OFF | PSCI_SYSTEM_RESET => {
                self.exit_code = Some(0);
                return true;
            }
            HVC_EXIT => {
                self.exit_code = Some(ctx.regs[1]);
                return true;
            }
            HVC_PUTCHAR => self.uart.push_byte(ctx.regs[1] as u8),
            HVC_TIME_NS => ctx.regs[0] = self.start.elapsed().as_nanos() as u64,
            _ => {}
        }
        false
    }
}

impl DeviceHandler for HarnessDevices {
    fn mmio_read(&mut self, pa: u64, _size: u8) -> u64 {
        if (PL011_BASE..PL011_BASE + PL011_SIZE).contains(&pa) {
            self.uart.read(pa - PL011_BASE)
        } else if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&pa) {
            self.gic.read_gicd(pa - GICD_BASE)
        } else if (GICC_BASE..GICC_BASE + GICC_SIZE).contains(&pa) {
            self.gic.read_gicc(pa - GICC_BASE)
        } else if (GICR_BASE..GICR_BASE + GICR_SIZE).contains(&pa) {
            // Minimal GICv3 redistributor identification.
            let off = pa - GICR_BASE;
            match off {
                0x0008 => 0x0000_0010, // GICR_TYPER: Last CPU (bit 4)
                _ => 0,
            }
        } else {
            0
        }
    }

    fn mmio_write(&mut self, pa: u64, _size: u8, val: u64) {
        if (PL011_BASE..PL011_BASE + PL011_SIZE).contains(&pa) {
            self.uart.write(pa - PL011_BASE, val);
        } else if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&pa) {
            self.gic.write_gicd(pa - GICD_BASE, val);
        } else if (GICC_BASE..GICC_BASE + GICC_SIZE).contains(&pa) {
            self.gic.write_gicc(pa - GICC_BASE, val);
        }
    }

    fn sysreg_read(&mut self, reg: u16) -> u64 {
        self.gic.read_sysreg(reg)
    }

    fn sysreg_write(&mut self, reg: u16, val: u64) {
        self.gic.write_sysreg(reg, val);
    }

    fn hvc(&mut self, _imm: u16, _pc: u64, ctx: &mut Context) -> bool {
        self.handle_hvc_or_smc(ctx)
    }

    fn smc(&mut self, _imm: u16, _pc: u64, ctx: &mut Context) -> bool {
        self.handle_hvc_or_smc(ctx)
    }

    fn poll_irq(&mut self, timer_ppi_mask: u64) -> bool {
        self.gic.timer_level = timer_ppi_mask;
        self.gic.uart_level = self.uart.irq_asserted();
        self.gic.irq_asserted()
    }

    fn timer_ppi_enabled_mask(&self) -> u64 {
        if (self.gic.gicd_ctlr & 1) == 0 || ((self.gic.gicc_ctlr & 1) == 0 && self.gic.icc_grp1_en == 0) {
            return 0;
        }
        let mut mask = 0u64;
        if (self.gic.enabled & (1u64 << IRQ_VTIMER)) != 0 && (self.gic.active & (1u64 << IRQ_VTIMER)) == 0 {
            mask |= 1;
        }
        if (self.gic.enabled & (1u64 << IRQ_PTIMER)) != 0 && (self.gic.active & (1u64 << IRQ_PTIMER)) == 0 {
            mask |= 2;
        }
        mask
    }

    fn on_wfi(&mut self, wait_ns: u64) {
        if wait_ns == 0 {
            return;
        }
        let capped = wait_ns.min(10_000_000);
        std::thread::sleep(Duration::from_nanos(capped));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pl011_tx_and_ids() {
        let mut uart = Pl011::new(false);
        assert_eq!(uart.read(0xFE0), 0x11);
        assert_eq!(uart.read(0xFF0), 0x0D);
        assert_eq!(uart.read(0xFF4), 0xF0);
        assert_eq!(uart.read(0x018) & (1 << 7), 1 << 7); // TXFE
        uart.write(0x000, b'H' as u64);
        uart.write(0x000, b'i' as u64);
        assert_eq!(uart.output(), b"Hi");
        uart.write(0x038, 1 << 5); // TXIM
        assert!(uart.irq_asserted());
        uart.write(0x044, 1 << 5); // TXIC
        assert!(!uart.irq_asserted());
    }

    #[test]
    fn gic_enable_sgi_timer_ack_eoi() {
        let mut gic = GicStub::default();
        assert!(!gic.irq_asserted());
        gic.write_gicd(0x000, 1); // GICD_CTLR
        gic.write_gicc(0x000, 1); // GICC_CTLR
        gic.write_gicd(0x100, (1 << 3) | (1 << IRQ_VTIMER)); // enable SGI 3 and PPI 27

        // SGI 3
        gic.write_gicd(0xF00, 3);
        assert!(gic.irq_asserted());
        assert_eq!(gic.read_gicc(0x00C), 3);
        assert!(!gic.irq_asserted());
        gic.write_gicc(0x010, 3);

        // Timer PPI 27
        gic.timer_level = 1;
        assert!(gic.irq_asserted());
        assert_eq!(gic.read_gicc(0x00C), IRQ_VTIMER as u64);
        assert!(!gic.irq_asserted()); // active masks re-delivery
        gic.timer_level = 0;
        gic.write_gicc(0x010, IRQ_VTIMER as u64);
        assert!(!gic.irq_asserted());
    }
}
