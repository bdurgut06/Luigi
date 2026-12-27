//! `cargo xtask libvirt`: domain XML, `virsh define` and a Luigi boot test on qemu:///session.
//!
//! Phase 1 uses libvirt's stock `type='qemu'` (TCG) domain and sets `LUIGI_REPLACE_TCG=1` in
//! `<qemu:env>`, so no libvirt changes are needed. Session domains need neither root, cgroups
//! device ACLs nor AppArmor.
//!
//! libvirt gives each domain its own `XDG_CACHE_HOME`, deleted when the domain stops, so the XML names the
//! translation cache directory with `LUIGI_CACHE_DIR`: the user's own for `xml`/`define`, `off` for `test`.

use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::{Result, create_parent, display_command, firmware, parse_memory_mib, parse_smp, run_tool};

const URI: &str = "qemu:///session";
const BOOT_TIMEOUT: Duration = Duration::from_secs(300);

pub const USAGE: &str = "\
usage: cargo xtask libvirt <xml|define|test> [options]
  xml                 print a domain XML for target/qemu-build/qemu-system-aarch64
  define              define the domain on qemu:///session (refuses an existing name)
  test                boot a uniquely named Alpine domain, check Luigi, then undefine it
options:
  --name N            domain name (default luigi-vm; test appends a unique suffix)
  --disk PATH         virtio disk image (default target/libvirt/<name>.qcow2)
  --iso PATH          CD-ROM image (default target/alpine/alpine-virt-3.21.10-aarch64.iso)
  --memory MIB        guest memory (default 1024)
  --smp N             vCPUs (default 1)
";

const DEFAULT_NAME: &str = "luigi-vm";
const DEFAULT_MEMORY_MIB: u64 = 1024;
const DEFAULT_ISO: &str = "alpine-virt-3.21.10-aarch64.iso";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Xml,
    Define,
    Test,
}

#[derive(Debug)]
struct Args {
    action: Action,
    name: String,
    disk: Option<PathBuf>,
    iso: Option<PathBuf>,
    memory_mib: u64,
    smp: u32,
}

#[derive(Clone, Debug)]
struct Domain {
    name: String,
    emulator: PathBuf,
    firmware_code: PathBuf,
    nvram_template: PathBuf,
    nvram: PathBuf,
    disk: Option<PathBuf>,
    iso: Option<PathBuf>,
    memory_mib: u64,
    smp: u32,
    serial_file: Option<PathBuf>,
    /// The `LUIGI_CACHE_DIR` of the domain.
    cache_dir: Option<String>,
}

/// The cache directory for a session domain: what `LUIGI_CACHE_DIR` says when defining it, else the directory that
/// QEMU would use when started by hand. `None` if there is neither.
fn session_cache_dir(
    explicit: Option<OsString>,
    xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
) -> Option<String> {
    let absolute = |v: Option<OsString>| v.map(PathBuf::from).filter(|p| p.is_absolute());
    let dir = match explicit {
        Some(dir) if dir.is_empty() || dir == "off" => return Some("off".into()),
        // libvirt starts QEMU elsewhere, so a relative path would name another directory.
        Some(dir) => std::path::absolute(dir).ok()?,
        None => absolute(xdg_cache_home)
            .or_else(|| absolute(home).map(|home| home.join(".cache")))?
            .join("luigi"),
    };
    dir.into_os_string().into_string().ok()
}

pub fn cli(target_dir: &Path, args: &[String]) -> Result {
    let parsed = parse(args)?;
    match parsed.action {
        Action::Xml => {
            let domain = make_domain(target_dir, &parsed, false)?;
            print!("{}", domain_xml(&domain));
            Ok(())
        }
        Action::Define => define(target_dir, &parsed),
        Action::Test => test(target_dir, &parsed),
    }
}

fn parse(args: &[String]) -> Result<Args> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(USAGE.into());
    };
    let action = match cmd.as_str() {
        "xml" => Action::Xml,
        "define" => Action::Define,
        "test" => Action::Test,
        _ => return Err(USAGE.into()),
    };
    let mut out = Args {
        action,
        name: DEFAULT_NAME.into(),
        disk: None,
        iso: None,
        memory_mib: DEFAULT_MEMORY_MIB,
        smp: 1,
    };
    let mut it = rest.iter();
    while let Some(arg) = it.next() {
        match (arg.as_str(), it.next()) {
            ("--name", Some(v)) => out.name = v.clone(),
            ("--disk", Some(v)) => out.disk = Some(PathBuf::from(v)),
            ("--iso", Some(v)) => out.iso = Some(PathBuf::from(v)),
            ("--memory", Some(v)) => out.memory_mib = parse_memory_mib(v)?,
            ("--smp", Some(v)) => out.smp = parse_smp(v)?,
            _ => return Err(USAGE.into()),
        }
    }
    if out.name.is_empty()
        || out.name.len() > 128
        || !out
            .name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'))
    {
        return Err(format!("bad domain name `{}`", out.name));
    }
    Ok(out)
}

fn absolute(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(env::current_dir()
            .map_err(|e| format!("cannot get current directory: {e}"))?
            .join(path))
    }
}

fn make_domain(target_dir: &Path, args: &Args, for_test: bool) -> Result<Domain> {
    let emulator = target_dir.join("qemu-build").join("qemu-system-aarch64");
    if !emulator.is_file() {
        return Err(format!(
            "{} not found; run `cargo xtask qemu` first",
            emulator.display()
        ));
    }
    let emulator = fs::canonicalize(&emulator).map_err(|e| format!("cannot resolve {}: {e}", emulator.display()))?;

    let name = if for_test {
        unique_name(&args.name)
    } else {
        args.name.clone()
    };
    let nvram = target_dir.join("libvirt").join(format!("{name}-nvram.fd"));
    let fw = firmware::prepare(target_dir, &nvram)?;
    let nvram_template = target_dir.join("firmware").join("edk2-arm-vars.fd");

    let disk = match &args.disk {
        Some(p) => Some(absolute(p)?),
        None if for_test => None,
        None => Some(target_dir.join("libvirt").join(format!("{name}.qcow2"))),
    };
    let iso = match &args.iso {
        Some(p) => Some(absolute(p)?),
        None if for_test => {
            let p = target_dir.join("alpine").join(DEFAULT_ISO);
            if !p.is_file() {
                return Err(format!("Alpine ISO {} not found; pass --iso PATH", p.display()));
            }
            Some(p)
        }
        None => None,
    };

    let serial_file = if for_test {
        Some(target_dir.join("libvirt").join(format!("test-{name}.serial.log")))
    } else {
        None
    };
    let cache_dir = if for_test {
        Some("off".into())
    } else {
        session_cache_dir(
            env::var_os("LUIGI_CACHE_DIR"),
            env::var_os("XDG_CACHE_HOME"),
            env::var_os("HOME"),
        )
    };
    Ok(Domain {
        name,
        emulator,
        firmware_code: fw.code,
        nvram_template,
        nvram: fw.vars,
        disk,
        iso,
        memory_mib: args.memory_mib,
        smp: args.smp,
        serial_file,
        cache_dir,
    })
}

fn unique_name(base: &str) -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("{base}-test-{}-{millis}", std::process::id())
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

fn disk_type(path: &Path) -> &'static str {
    let mut magic = [0u8; 4];
    if let Ok(mut f) = fs::File::open(path) {
        if f.read_exact(&mut magic).is_ok() && &magic == b"QFI\xfb" {
            return "qcow2";
        }
        return "raw";
    }
    "qcow2"
}

fn domain_xml(d: &Domain) -> String {
    let name = xml_escape(&d.name);
    let emulator = xml_escape(&d.emulator.to_string_lossy());
    let code = xml_escape(&d.firmware_code.to_string_lossy());
    let template = xml_escape(&d.nvram_template.to_string_lossy());
    let nvram = xml_escape(&d.nvram.to_string_lossy());
    let mut xml = format!(
        "<domain type='qemu' xmlns:qemu='http://libvirt.org/schemas/domain/qemu/1.0'>\n  \
         <name>{name}</name>\n  \
         <memory unit='MiB'>{}</memory>\n  \
         <vcpu>{}</vcpu>\n  \
         <os>\n    <type arch='aarch64' machine='virt'>hvm</type>\n    \
         <loader readonly='yes' type='pflash' format='raw'>{code}</loader>\n    \
         <nvram template='{template}' format='raw'>{nvram}</nvram>\n",
        d.memory_mib, d.smp
    );
    if d.iso.is_some() {
        xml.push_str("    <boot dev='cdrom'/>\n");
    }
    xml.push_str("    <boot dev='hd'/>\n  </os>\n");
    xml.push_str("  <cpu mode='maximum'/>\n  <features>\n    <acpi/>\n    <gic version='3'/>\n  </features>\n");
    xml.push_str("  <devices>\n");
    xml.push_str(&format!("    <emulator>{emulator}</emulator>\n"));

    if let Some(disk) = &d.disk {
        let disk_path = xml_escape(&disk.to_string_lossy());
        let ty = disk_type(disk);
        xml.push_str(&format!(
            "    <disk type='file' device='disk'>\n      \
             <driver name='qemu' type='{ty}'/>\n      \
             <source file='{disk_path}'/>\n      \
             <target dev='vda' bus='virtio'/>\n    </disk>\n"
        ));
    }
    if let Some(iso) = &d.iso {
        let iso_path = xml_escape(&iso.to_string_lossy());
        xml.push_str(&format!(
            "    <controller type='scsi' index='0' model='virtio-scsi'/>\n    \
             <disk type='file' device='cdrom'>\n      \
             <driver name='qemu' type='raw'/>\n      \
             <source file='{iso_path}'/>\n      \
             <target dev='sda' bus='scsi'/>\n      \
             <readonly/>\n    </disk>\n"
        ));
    }
    xml.push_str(
        "    <interface type='user'>\n      <model type='virtio'/>\n    </interface>\n    \
         <rng model='virtio'>\n      <backend model='random'>/dev/urandom</backend>\n    </rng>\n    \
         <graphics type='vnc' port='-1' autoport='yes' listen='127.0.0.1'/>\n    \
         <video>\n      <model type='virtio' heads='1' primary='yes'/>\n    </video>\n    \
         <controller type='usb' model='qemu-xhci'/>\n    \
         <input type='tablet' bus='usb'/>\n    \
         <input type='keyboard' bus='usb'/>\n",
    );
    if let Some(log) = &d.serial_file {
        let log = xml_escape(&log.to_string_lossy());
        xml.push_str(&format!(
            "    <serial type='file'>\n      \
             <source path='{log}'/>\n      \
             <target type='system-serial' port='0'>\n        <model name='pl011'/>\n      </target>\n    </serial>\n"
        ));
    } else {
        xml.push_str(
            "    <serial type='pty'>\n      \
             <target type='system-serial' port='0'>\n        <model name='pl011'/>\n      </target>\n    </serial>\n    \
             <console type='pty'>\n      <target type='serial' port='0'/>\n    </console>\n",
        );
    }
    xml.push_str(
        "    <channel type='unix'>\n      <target type='virtio' name='org.qemu.guest_agent.0'/>\n    </channel>\n  \
         </devices>\n  \
         <qemu:commandline>\n    <qemu:env name='LUIGI_REPLACE_TCG' value='1'/>\n",
    );
    if let Some(dir) = &d.cache_dir {
        let dir = xml_escape(dir);
        xml.push_str(&format!("    <qemu:env name='LUIGI_CACHE_DIR' value='{dir}'/>\n"));
    }
    xml.push_str("  </qemu:commandline>\n</domain>\n");
    xml
}

fn virsh(args: &[&str]) -> Command {
    let mut cmd = Command::new("virsh");
    cmd.args(["--connect", URI]).args(args);
    cmd
}

fn virsh_output(args: &[&str]) -> Result<String> {
    let mut cmd = virsh(args);
    let shown = display_command(&cmd);
    let out = cmd.output().map_err(|e| format!("cannot run `{shown}`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("`{shown}` failed: {}\n{stderr}", out.status));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn domain_names() -> Result<Vec<String>> {
    let out = virsh_output(&["list", "--all", "--name"])?;
    Ok(out
        .lines()
        .map(|l| l.trim().to_owned())
        .filter(|l| !l.is_empty())
        .collect())
}

fn check_name_free(name: &str) -> Result {
    if domain_names()?.iter().any(|n| n == name) {
        return Err(format!("domain `{name}` already exists; refusing to overwrite it"));
    }
    Ok(())
}

fn ensure_disk(path: &Path) -> Result {
    if path.exists() {
        return Ok(());
    }
    create_parent(path)?;
    let mut cmd = Command::new("qemu-img");
    cmd.arg("create").arg("-f").arg("qcow2").arg(path).arg("20G");
    run_tool(&mut cmd)?;
    Ok(())
}

fn define(target_dir: &Path, args: &Args) -> Result {
    let domain = make_domain(target_dir, args, false)?;
    check_name_free(&domain.name)?;
    if let Some(disk) = &domain.disk {
        ensure_disk(disk)?;
    }
    let xml_path = target_dir.join("libvirt").join(format!("{}.xml", domain.name));
    let xml = domain_xml(&domain);
    create_parent(&xml_path)?;
    fs::write(&xml_path, xml).map_err(|e| format!("cannot write {}: {e}", xml_path.display()))?;
    let status = virsh(&["define", &xml_path.to_string_lossy()])
        .status()
        .map_err(|e| format!("cannot run virsh: {e}"))?;
    if !status.success() {
        return Err(format!("virsh define failed: {status}"));
    }
    println!("defined `{}` (XML: {})", domain.name, xml_path.display());
    Ok(())
}

fn test(target_dir: &Path, args: &Args) -> Result {
    let domain = make_domain(target_dir, args, true)?;
    check_name_free(&domain.name)?;
    if let Some(disk) = &domain.disk {
        ensure_disk(disk)?;
    }
    let xml_path = target_dir.join("libvirt").join(format!("{}.xml", domain.name));
    create_parent(&xml_path)?;
    fs::write(&xml_path, domain_xml(&domain)).map_err(|e| format!("cannot write {}: {e}", xml_path.display()))?;
    if let Some(log) = &domain.serial_file {
        let _ = fs::remove_file(log);
        create_parent(log)?;
    }

    let name = domain.name.clone();
    let mut defined = false;
    let mut active = false;
    let result = (|| -> Result {
        println!("defining test domain `{name}`");
        let mut cmd = virsh(&["define", &xml_path.to_string_lossy()]);
        run_tool(&mut cmd)?;
        defined = true;

        let mut cmd = virsh(&["start", "--domain", &name]);
        run_tool(&mut cmd)?;
        active = true;

        wait_for_login(&domain, BOOT_TIMEOUT)?;
        let out = virsh_output(&["qemu-monitor-command", "--domain", &name, "--hmp", "info accelerators"])?;
        println!("{}", out.trim_end());
        if !out.contains("[luigi]") {
            return Err(format!(
                "domain `{name}` is not running the luigi accelerator; info accelerators said:\n{out}"
            ));
        }
        println!("verified: `{name}` runs on the luigi accelerator");
        Ok(())
    })();

    let mut cleanup_errors = Vec::new();
    if active {
        let mut cmd = virsh(&["destroy", "--domain", &name]);
        if let Err(e) = run_tool(&mut cmd) {
            cleanup_errors.push(e);
        }
    }
    if defined {
        let mut cmd = virsh(&["undefine", "--domain", &name, "--nvram"]);
        if let Err(e) = run_tool(&mut cmd) {
            cleanup_errors.push(e);
        }
    }
    match (result, cleanup_errors.is_empty()) {
        (Ok(()), true) => Ok(()),
        (Err(e), true) => Err(e),
        (Ok(()), false) => Err(format!("cleanup failed: {}", cleanup_errors.join("; "))),
        (Err(e), false) => Err(format!("{e}\ncleanup failed: {}", cleanup_errors.join("; "))),
    }
}

fn wait_for_login(domain: &Domain, timeout: Duration) -> Result {
    let Some(log) = &domain.serial_file else {
        return Err("test domain has no serial log".into());
    };
    let start = Instant::now();
    let mut offset = 0u64;
    let mut text = String::new();
    while start.elapsed() < timeout {
        if let Ok(mut f) = fs::File::open(log) {
            let len = f.metadata().map(|m| m.len()).unwrap_or(0);
            if len > offset {
                let _ = std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(offset));
                let mut buf = vec![0u8; (len - offset) as usize];
                if let Ok(n) = f.read(&mut buf) {
                    text.push_str(&String::from_utf8_lossy(&buf[..n]));
                    offset += n as u64;
                }
            }
        }
        if text.contains("login:") {
            println!("serial console login prompt after {:.2?}", start.elapsed());
            return Ok(());
        }
        if start.elapsed() > Duration::from_secs(2)
            && let Ok(state) = virsh_output(&["domstate", "--domain", &domain.name])
            && !state.contains("running")
        {
            return Err(format!(
                "domain `{}` stopped before login; state: {}; serial log:\n{}",
                domain.name,
                state.trim(),
                tail(&text)
            ));
        }
        thread::sleep(Duration::from_millis(250));
    }
    Err(format!(
        "timed out after {timeout:.0?} waiting for `login:` on serial log {}:\n{}",
        log.display(),
        tail(&text)
    ))
}

fn tail(s: &str) -> String {
    let n = s.chars().count().saturating_sub(4000);
    s.chars().skip(n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(serial_file: Option<PathBuf>) -> Domain {
        Domain {
            name: "vm&<>'".into(),
            emulator: PathBuf::from("/opt/luigi/bin/qemu-system-aarch64"),
            firmware_code: PathBuf::from("/firmware/edk2-aarch64-code.fd"),
            nvram_template: PathBuf::from("/firmware/edk2-arm-vars.fd"),
            nvram: PathBuf::from("/var/lib/nvram/a&b<c>d\"e'f.fd"),
            disk: Some(PathBuf::from("/home/u/VMs/test & <1> \"q\".qcow2")),
            iso: Some(PathBuf::from("/isos/a&b<c>d.iso")),
            memory_mib: 2048,
            smp: 2,
            serial_file,
            cache_dir: Some("/home/u/a&b/.cache/luigi".into()),
        }
    }

    #[test]
    fn escapes_special_characters_in_xml() {
        let xml = domain_xml(&sample(None));
        assert!(xml.contains("<name>vm&amp;&lt;&gt;&apos;</name>"));
        assert!(
            xml.contains("<loader readonly='yes' type='pflash' format='raw'>/firmware/edk2-aarch64-code.fd</loader>")
        );
        assert!(xml.contains("<nvram template='/firmware/edk2-arm-vars.fd' format='raw'>/var/lib/nvram/a&amp;b&lt;c&gt;d&quot;e&apos;f.fd</nvram>"));
        assert!(xml.contains("<source file='/home/u/VMs/test &amp; &lt;1&gt; &quot;q&quot;.qcow2'/>"));
        assert!(xml.contains("<source file='/isos/a&amp;b&lt;c&gt;d.iso'/>"));
        assert!(xml.contains("<gic version='3'/>"));
        assert!(xml.contains("<cpu mode='maximum'/>"));
        assert!(xml.contains("<emulator>/opt/luigi/bin/qemu-system-aarch64</emulator>"));
        assert!(xml.contains("<qemu:env name='LUIGI_REPLACE_TCG' value='1'/>"));
        assert!(xml.contains("<qemu:env name='LUIGI_CACHE_DIR' value='/home/u/a&amp;b/.cache/luigi'/>"));
        assert!(xml.contains("<memory unit='MiB'>2048</memory>"));
        assert!(xml.contains("<vcpu>2</vcpu>"));
        assert!(!xml.contains("<cpu mode='maximum'><gic"));
    }

    #[test]
    fn test_domain_uses_serial_file() {
        let xml = domain_xml(&sample(Some(PathBuf::from("/tmp/test & log"))));
        assert!(xml.contains("<serial type='file'>"));
        assert!(xml.contains("<source path='/tmp/test &amp; log'/>"));
        assert!(!xml.contains("<console"));
        assert!(xml.contains("<boot dev='cdrom'/>"));
    }

    #[test]
    fn session_domains_get_the_users_cache_directory() {
        let os = |s: &str| Some(OsString::from(s));
        let dir = |s: &str| Some(s.to_owned());
        assert_eq!(session_cache_dir(None, None, os("/h")), dir("/h/.cache/luigi"));
        assert_eq!(session_cache_dir(None, os("/x"), os("/h")), dir("/x/luigi"));
        assert_eq!(session_cache_dir(None, os("rel"), os("/h")), dir("/h/.cache/luigi"));
        assert_eq!(session_cache_dir(None, None, None), None);
        assert_eq!(session_cache_dir(os("/c"), os("/x"), os("/h")), dir("/c"));
        assert_eq!(session_cache_dir(os(""), None, os("/h")), dir("off"));
        assert_eq!(session_cache_dir(os("off"), None, os("/h")), dir("off"));
        assert!(session_cache_dir(os("rel"), None, None).is_some_and(|d| d.starts_with('/') && d.ends_with("rel")));
    }

    #[test]
    fn parses_usage() {
        let a = parse(&[
            "xml".into(),
            "--name".into(),
            "a-b".into(),
            "--smp".into(),
            "4".into(),
            "--memory".into(),
            "512".into(),
        ])
        .unwrap();
        assert_eq!(a.action, Action::Xml);
        assert_eq!(a.name, "a-b");
        assert_eq!(a.smp, 4);
        assert_eq!(a.memory_mib, 512);
        assert!(parse(&["bad".into()]).is_err());
        assert!(parse(&["xml".into(), "--name".into(), "a b".into()]).is_err());
    }
}
