//! Text format: printer and parser, round-trip tested.
//!
//! ```text
//! region 0x40000000
//! b0:
//!   v0:i64 = get_reg x1
//!   v1:i64 = const 0x10
//!   v2:i64 = add v0, v1
//!   set_reg x0, v2
//!   v3:flags = sub_flags v0, v1
//!   v4:i1 = cond v3, eq
//!   cond_br v4, b1, b2
//! b1:
//!   exit_direct 0x40000010
//! b2:
//!   exit_exception svc, 0x40000004, 0x0
//! ```
//!
//! Loads and stores with an ordering other than `plain` are written `load.acquire`, `store.release`, ….
//! The printer numbers values and blocks in order, so printing a parsed region reproduces its text. The parser
//! numbers blocks in the order their labels appear. `#` starts a comment.

use core::fmt::{self, Write as _};
use std::collections::HashMap;

use crate::inst::{Block, Inst, Value};
use crate::region::Region;
use crate::types::{
    AlignCheck, AtomicOp, BinaryOp, Cond, ExceptionKind, ExtOp, FenceKind, GuestReg, IntCC, Ordering, Type, UnaryOp,
};

/// Prints `region` in the text format.
pub fn print(region: &Region) -> String {
    let mut names = HashMap::new();
    for b in region.blocks() {
        for &v in region.block_insts(b) {
            if region.data(v).ty.is_some() {
                let n = names.len();
                names.insert(v, n);
            }
        }
    }
    let name = |v: Value| match names.get(&v) {
        Some(n) => format!("v{n}"),
        None => format!("?{}", v.0),
    };

    let suffix = if region.relocatable { " relocatable" } else { "" };
    let mut out = format!("region {:#x}{suffix}\n", region.entry_pc);
    for b in region.blocks() {
        let _ = writeln!(out, "b{}:", b.0);
        for &v in region.block_insts(b) {
            let data = region.data(v);
            out.push_str("  ");
            if let Some(ty) = data.ty {
                let _ = write!(out, "{}:{ty} = ", name(v));
            }
            out.push_str(&format_inst(&data.inst, &name));
            out.push('\n');
        }
    }
    out
}

fn format_inst(inst: &Inst, name: &dyn Fn(Value) -> String) -> String {
    let mut s = String::from(inst.mnemonic());
    let push_ord = |s: &mut String, ord: Ordering| {
        if ord != Ordering::Plain {
            s.push('.');
            s.push_str(ord.name());
        }
    };
    let mut ops: Vec<String> = Vec::new();
    match inst {
        Inst::Const { value } => ops.push(format!("{:#x}", value.get())),
        Inst::GetReg { reg } => ops.push(reg.to_string()),
        Inst::SetReg { reg, value } => ops.extend([reg.to_string(), name(*value)]),
        Inst::Icmp { cc, lhs, rhs } => ops.extend([cc.to_string(), name(*lhs), name(*rhs)]),
        Inst::Extract { arg, lsb, width, .. } => ops.extend([name(*arg), lsb.to_string(), width.to_string()]),
        Inst::Deposit { dst, src, lsb, width } => {
            ops.extend([name(*dst), name(*src), lsb.to_string(), width.to_string()])
        }
        Inst::Cond { flags, cc } => ops.extend([name(*flags), cc.to_string()]),
        Inst::Load { addr, ord, unpriv } => {
            push_ord(&mut s, *ord);
            if *unpriv {
                s.push_str(".unpriv");
            }
            ops.push(name(*addr));
        }
        Inst::Store {
            addr,
            value,
            ord,
            unpriv,
        } => {
            push_ord(&mut s, *ord);
            if *unpriv {
                s.push_str(".unpriv");
            }
            ops.extend([name(*addr), name(*value)]);
        }
        Inst::Fence { kind } => ops.push(kind.to_string()),
        Inst::CheckAlign { addr, check } => ops.extend([name(*addr), check.to_string()]),
        Inst::GetVregHalf { reg, hi } => ops.extend([format!("v{reg}"), if *hi { "1" } else { "0" }.into()]),
        Inst::SetVregHalf { reg, hi, value } => {
            ops.extend([format!("v{reg}"), if *hi { "1" } else { "0" }.into(), name(*value)])
        }
        Inst::GetCasOld { hi } => ops.push(if *hi { "1" } else { "0" }.into()),
        Inst::CallHelper { id, imm, arg0, arg1 } => {
            ops.extend([format!("{id}"), format!("{imm:#x}"), name(*arg0), name(*arg1)])
        }
        Inst::SetExcl {
            addr,
            val_lo,
            val_hi,
            size,
        } => ops.extend([name(*addr), name(*val_lo), name(*val_hi), size.to_string()]),
        Inst::StoreExcl {
            addr,
            val_lo,
            val_hi,
            size,
            ord,
        } => {
            push_ord(&mut s, *ord);
            ops.extend([name(*addr), name(*val_lo), name(*val_hi), size.to_string()]);
        }
        Inst::AtomicRmw { op, addr, value, ord } => {
            push_ord(&mut s, *ord);
            ops.extend([op.to_string(), name(*addr), name(*value)]);
        }
        Inst::CmpXchg {
            addr,
            expected,
            desired,
            ord,
        } => {
            push_ord(&mut s, *ord);
            ops.extend([name(*addr), name(*expected), name(*desired)]);
        }
        Inst::CasPair {
            addr,
            exp_lo,
            exp_hi,
            des_lo,
            des_hi,
            size,
            ord,
        } => {
            push_ord(&mut s, *ord);
            ops.extend([
                name(*addr),
                name(*exp_lo),
                name(*exp_hi),
                name(*des_lo),
                name(*des_hi),
                size.to_string(),
            ]);
        }
        Inst::Br { target } => ops.push(format!("b{}", target.0)),
        Inst::CondBr { cond, then, els } => ops.extend([name(*cond), format!("b{}", then.0), format!("b{}", els.0)]),
        Inst::ExitDirect { pc } => ops.push(format!("{pc:#x}")),
        Inst::ExitException { kind, pc, imm } => {
            ops.extend([kind.to_string(), format!("{pc:#x}"), format!("{imm:#x}")])
        }
        _ => inst.for_each_arg(|v| ops.push(name(v))),
    }
    if !ops.is_empty() {
        s.push(' ');
        s.push_str(&ops.join(", "));
    }
    s
}

/// A text-format syntax error.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParseError {
    /// 1-based line number.
    pub line: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for ParseError {}

enum Line<'a> {
    Header(&'a str),
    Label(&'a str),
    Inst {
        result: Option<(&'a str, &'a str)>,
        body: &'a str,
    },
}

fn classify(text: &str) -> Result<Option<Line<'_>>, String> {
    let text = text.split('#').next().unwrap_or("").trim();
    if text.is_empty() {
        return Ok(None);
    }
    if let Some(rest) = text.strip_prefix("region ") {
        return Ok(Some(Line::Header(rest.trim())));
    }
    if let Some(label) = text.strip_suffix(':') {
        return Ok(Some(Line::Label(label.trim())));
    }
    if let Some((lhs, body)) = text.split_once('=') {
        let (name, ty) = lhs.trim().split_once(':').ok_or("expected `vN:type = ...`")?;
        return Ok(Some(Line::Inst {
            result: Some((name.trim(), ty.trim())),
            body: body.trim(),
        }));
    }
    Ok(Some(Line::Inst {
        result: None,
        body: text,
    }))
}

/// Parses a region from the text format. Value and block names may be used before the line that defines them.
pub fn parse(text: &str) -> Result<Region, ParseError> {
    let lines: Vec<(usize, Line<'_>)> = text
        .lines()
        .enumerate()
        .filter_map(|(i, l)| match classify(l) {
            Ok(Some(line)) => Some(Ok((i + 1, line))),
            Ok(None) => None,
            Err(message) => Some(Err(ParseError { line: i + 1, message })),
        })
        .collect::<Result<_, _>>()?;

    // Pass 1: names. Instruction lines become arena entries in order, so their index is known up front.
    let mut values = HashMap::new();
    let mut blocks = HashMap::new();
    let mut inst_count = 0u32;
    for (line, l) in &lines {
        match l {
            Line::Label(name) => {
                let id = blocks.len() as u32;
                if blocks.insert(*name, Block(id)).is_some() {
                    return Err(ParseError {
                        line: *line,
                        message: format!("block {name} defined twice"),
                    });
                }
            }
            Line::Inst { result, .. } => {
                if let Some((name, _)) = result
                    && values.insert(*name, Value(inst_count)).is_some()
                {
                    return Err(ParseError {
                        line: *line,
                        message: format!("value {name} defined twice"),
                    });
                }
                inst_count += 1;
            }
            Line::Header(_) => {}
        }
    }

    // Pass 2: instructions.
    let mut region = None;
    let mut current: Option<Block> = None;
    for (line, l) in &lines {
        let fail = |message: String| ParseError { line: *line, message };
        match l {
            Line::Header(pc) => {
                if region.is_some() {
                    return Err(fail("second region header".into()));
                }
                let (pc, relocatable) = match pc.strip_suffix(" relocatable") {
                    Some(pc) => (pc.trim(), true),
                    None => (*pc, false),
                };
                let mut r = Region::new(parse_u64(pc).map_err(fail)?);
                r.relocatable = relocatable;
                region = Some(r);
            }
            Line::Label(name) => {
                let r = region.as_mut().ok_or_else(|| fail("missing `region` header".into()))?;
                let b = blocks[name];
                while r.num_blocks() <= b.index() {
                    r.add_block();
                }
                current = Some(b);
            }
            Line::Inst { result, body } => {
                let r = region.as_mut().ok_or_else(|| fail("missing `region` header".into()))?;
                let b = current.ok_or_else(|| fail("instruction before the first block label".into()))?;
                let ty = match result {
                    Some((_, ty)) => Some(Type::from_name(ty).ok_or_else(|| fail(format!("unknown type `{ty}`")))?),
                    None => None,
                };
                let inst = parse_inst(body, &values, &blocks).map_err(fail)?;
                let v = r.push_inst(inst, ty);
                r.block_insts_mut(b).push(v);
            }
        }
    }
    let mut region = region.ok_or(ParseError {
        line: 0,
        message: "missing `region` header".into(),
    })?;
    if region.num_blocks() == 0 {
        region.add_block();
    }
    Ok(region)
}

fn parse_u64(s: &str) -> Result<u64, String> {
    let s = s.trim();
    let r = if let Some(hex) = s.strip_prefix("0x") {
        u64::from_str_radix(hex, 16)
    } else {
        s.parse()
    };
    r.map_err(|_| format!("bad number `{s}`"))
}

fn parse_u128(s: &str) -> Result<u128, String> {
    let s = s.trim();
    let r = if let Some(hex) = s.strip_prefix("0x") {
        u128::from_str_radix(hex, 16)
    } else {
        s.parse()
    };
    r.map_err(|_| format!("bad number `{s}`"))
}

fn parse_inst(body: &str, values: &HashMap<&str, Value>, blocks: &HashMap<&str, Block>) -> Result<Inst, String> {
    let (mnemonic, rest) = body.split_once(char::is_whitespace).unwrap_or((body, ""));
    let ops: Vec<&str> = if rest.trim().is_empty() {
        Vec::new()
    } else {
        rest.split(',').map(str::trim).collect()
    };
    let (base, suffix) = mnemonic.split_once('.').map_or((mnemonic, None), |(b, s)| (b, Some(s)));

    let want = |n: usize| {
        if ops.len() == n {
            Ok(())
        } else {
            Err(format!("`{base}` takes {n} operands, got {}", ops.len()))
        }
    };
    let val = |s: &str| values.get(s).copied().ok_or_else(|| format!("unknown value `{s}`"));
    let blk = |s: &str| blocks.get(s).copied().ok_or_else(|| format!("unknown block `{s}`"));
    let num_u8 = |s: &str| s.parse::<u8>().map_err(|_| format!("bad number `{s}`"));
    let reg = |s: &str| GuestReg::parse(s).ok_or_else(|| format!("bad register `{s}`"));
    let parse_mem_suffix = || -> Result<(Ordering, bool), String> {
        let Some(mut s) = suffix else {
            return Ok((Ordering::Plain, false));
        };
        let unpriv = if s == "unpriv" {
            s = "";
            true
        } else if let Some(rest) = s.strip_suffix(".unpriv") {
            s = rest;
            true
        } else {
            false
        };
        let ord = if s.is_empty() {
            Ordering::Plain
        } else {
            Ordering::from_name(s).ok_or_else(|| format!("bad ordering `{s}`"))?
        };
        Ok((ord, unpriv))
    };
    if suffix.is_some()
        && !matches!(
            base,
            "load" | "store" | "store_excl" | "atomic_rmw" | "cmpxchg" | "cas_pair"
        )
    {
        return Err(format!("unknown instruction `{mnemonic}`"));
    }

    if let Some(op) = UnaryOp::from_name(base) {
        want(1)?;
        return Ok(Inst::Unary { op, arg: val(ops[0])? });
    }
    if let Some(op) = BinaryOp::from_name(base) {
        want(2)?;
        return Ok(Inst::Binary {
            op,
            lhs: val(ops[0])?,
            rhs: val(ops[1])?,
        });
    }
    if let Some(op) = ExtOp::from_name(base) {
        want(1)?;
        return Ok(Inst::Ext { op, arg: val(ops[0])? });
    }
    let three = |ops: &[&str]| -> Result<(Value, Value, Value), String> {
        want(3)?;
        Ok((val(ops[0])?, val(ops[1])?, val(ops[2])?))
    };
    Ok(match base {
        "const" => {
            want(1)?;
            Inst::Const {
                value: parse_u128(ops[0])?.into(),
            }
        }
        "get_reg" => {
            want(1)?;
            Inst::GetReg { reg: reg(ops[0])? }
        }
        "set_reg" => {
            want(2)?;
            Inst::SetReg {
                reg: reg(ops[0])?,
                value: val(ops[1])?,
            }
        }
        "get_flags" => {
            want(0)?;
            Inst::GetFlags
        }
        "set_flags" => {
            want(1)?;
            Inst::SetFlags { flags: val(ops[0])? }
        }
        "get_vreg_half" => {
            want(2)?;
            let r: u8 = ops[0]
                .strip_prefix('v')
                .and_then(|x| x.parse().ok())
                .ok_or_else(|| format!("bad vreg `{}`", ops[0]))?;
            let hi = num_u8(ops[1])? != 0;
            Inst::GetVregHalf { reg: r, hi }
        }
        "set_vreg_half" => {
            want(3)?;
            let r: u8 = ops[0]
                .strip_prefix('v')
                .and_then(|x| x.parse().ok())
                .ok_or_else(|| format!("bad vreg `{}`", ops[0]))?;
            let hi = num_u8(ops[1])? != 0;
            Inst::SetVregHalf {
                reg: r,
                hi,
                value: val(ops[2])?,
            }
        }
        "get_pc_page" => {
            want(0)?;
            Inst::GetPcPage
        }
        "get_fpcr" => {
            want(0)?;
            Inst::GetFpcr
        }
        "set_fpcr" => {
            want(1)?;
            Inst::SetFpcr { value: val(ops[0])? }
        }
        "get_fpsr" => {
            want(0)?;
            Inst::GetFpsr
        }
        "set_fpsr" => {
            want(1)?;
            Inst::SetFpsr { value: val(ops[0])? }
        }
        "get_cas_old" => {
            want(1)?;
            Inst::GetCasOld {
                hi: num_u8(ops[0])? != 0,
            }
        }
        "call_helper" => {
            want(4)?;
            let id = parse_u64(ops[0])? as u16;
            let imm = parse_u64(ops[1])? as u32;
            Inst::CallHelper {
                id,
                imm,
                arg0: val(ops[2])?,
                arg1: val(ops[3])?,
            }
        }
        "set_excl" => {
            want(4)?;
            Inst::SetExcl {
                addr: val(ops[0])?,
                val_lo: val(ops[1])?,
                val_hi: val(ops[2])?,
                size: num_u8(ops[3])?,
            }
        }
        "sev" => {
            want(0)?;
            Inst::Sev
        }
        "clrex" => {
            want(0)?;
            Inst::Clrex
        }
        "store_excl" => {
            want(4)?;
            let (ord, _) = parse_mem_suffix()?;
            Inst::StoreExcl {
                addr: val(ops[0])?,
                val_lo: val(ops[1])?,
                val_hi: val(ops[2])?,
                size: num_u8(ops[3])?,
                ord,
            }
        }
        "atomic_rmw" => {
            want(3)?;
            let (ord, _) = parse_mem_suffix()?;
            let op = AtomicOp::from_name(ops[0]).ok_or_else(|| format!("bad atomic op `{}`", ops[0]))?;
            Inst::AtomicRmw {
                op,
                addr: val(ops[1])?,
                value: val(ops[2])?,
                ord,
            }
        }
        "cmpxchg" => {
            want(3)?;
            let (ord, _) = parse_mem_suffix()?;
            Inst::CmpXchg {
                addr: val(ops[0])?,
                expected: val(ops[1])?,
                desired: val(ops[2])?,
                ord,
            }
        }
        "cas_pair" => {
            want(6)?;
            let (ord, _) = parse_mem_suffix()?;
            Inst::CasPair {
                addr: val(ops[0])?,
                exp_lo: val(ops[1])?,
                exp_hi: val(ops[2])?,
                des_lo: val(ops[3])?,
                des_hi: val(ops[4])?,
                size: num_u8(ops[5])?,
                ord,
            }
        }
        "icmp" => {
            want(3)?;
            let cc = IntCC::from_name(ops[0]).ok_or_else(|| format!("bad predicate `{}`", ops[0]))?;
            Inst::Icmp {
                cc,
                lhs: val(ops[1])?,
                rhs: val(ops[2])?,
            }
        }
        "extract" | "sextract" => {
            want(3)?;
            Inst::Extract {
                arg: val(ops[0])?,
                lsb: num_u8(ops[1])?,
                width: num_u8(ops[2])?,
                signed: base == "sextract",
            }
        }
        "deposit" => {
            want(4)?;
            Inst::Deposit {
                dst: val(ops[0])?,
                src: val(ops[1])?,
                lsb: num_u8(ops[2])?,
                width: num_u8(ops[3])?,
            }
        }
        "select" => {
            let (cond, then, els) = three(&ops)?;
            Inst::Select { cond, then, els }
        }
        "adc" => {
            let (lhs, rhs, carry) = three(&ops)?;
            Inst::Adc { lhs, rhs, carry }
        }
        "sbc" => {
            let (lhs, rhs, carry) = three(&ops)?;
            Inst::Sbc { lhs, rhs, carry }
        }
        "add_flags" => {
            want(2)?;
            Inst::AddFlags {
                lhs: val(ops[0])?,
                rhs: val(ops[1])?,
            }
        }
        "sub_flags" => {
            want(2)?;
            Inst::SubFlags {
                lhs: val(ops[0])?,
                rhs: val(ops[1])?,
            }
        }
        "adc_flags" => {
            let (lhs, rhs, carry) = three(&ops)?;
            Inst::AdcFlags { lhs, rhs, carry }
        }
        "sbc_flags" => {
            let (lhs, rhs, carry) = three(&ops)?;
            Inst::SbcFlags { lhs, rhs, carry }
        }
        "logic_flags" => {
            want(1)?;
            Inst::LogicFlags { arg: val(ops[0])? }
        }
        "cond" => {
            want(2)?;
            let cc = Cond::from_name(ops[1]).ok_or_else(|| format!("bad condition `{}`", ops[1]))?;
            Inst::Cond {
                flags: val(ops[0])?,
                cc,
            }
        }
        "flags_pack" => {
            want(1)?;
            Inst::FlagsPack { flags: val(ops[0])? }
        }
        "flags_unpack" => {
            want(1)?;
            Inst::FlagsUnpack { arg: val(ops[0])? }
        }
        "load" => {
            want(1)?;
            let (ord, unpriv) = parse_mem_suffix()?;
            Inst::Load {
                addr: val(ops[0])?,
                ord,
                unpriv,
            }
        }
        "store" => {
            want(2)?;
            let (ord, unpriv) = parse_mem_suffix()?;
            Inst::Store {
                addr: val(ops[0])?,
                value: val(ops[1])?,
                ord,
                unpriv,
            }
        }
        "fence" => {
            want(1)?;
            Inst::Fence {
                kind: FenceKind::from_name(ops[0]).ok_or_else(|| format!("bad fence `{}`", ops[0]))?,
            }
        }
        "check_align" => {
            want(2)?;
            Inst::CheckAlign {
                addr: val(ops[0])?,
                check: AlignCheck::from_name(ops[1]).ok_or_else(|| format!("bad alignment check `{}`", ops[1]))?,
            }
        }
        "br" => {
            want(1)?;
            Inst::Br { target: blk(ops[0])? }
        }
        "cond_br" => {
            want(3)?;
            Inst::CondBr {
                cond: val(ops[0])?,
                then: blk(ops[1])?,
                els: blk(ops[2])?,
            }
        }
        "exit_direct" => {
            want(1)?;
            Inst::ExitDirect { pc: parse_u64(ops[0])? }
        }
        "exit_indirect" => {
            want(1)?;
            Inst::ExitIndirect { target: val(ops[0])? }
        }
        "exit_exception" => {
            want(3)?;
            let kind = ExceptionKind::from_name(ops[0]).ok_or_else(|| format!("bad exception kind `{}`", ops[0]))?;
            let imm = u32::try_from(parse_u64(ops[2])?).map_err(|_| "immediate out of range".to_string())?;
            Inst::ExitException {
                kind,
                pc: parse_u64(ops[1])?,
                imm,
            }
        }
        _ => return Err(format!("unknown instruction `{mnemonic}`")),
    })
}
