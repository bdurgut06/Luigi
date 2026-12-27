//! `cargo xtask install <alpine|debian|fedora>`: unattended arm64 installs onto a fresh qcow2 disk.
//!
//! The installer runs through UEFI firmware with a virtio-blk disk, virtio-net user networking, virtio-rng and
//! the serial console. After the installer reboots, the same disk is booted without the ISO and checked.

use std::env;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::alpine;
use crate::firmware;
use crate::linux::{Console, Disk, SpawnOptions};
use crate::{Result, create_parent, run_tool};

const BOOT_TIMEOUT: Duration = Duration::from_secs(900);
const INSTALL_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const LOGIN_TIMEOUT: Duration = Duration::from_secs(300);
const COMMAND_TIMEOUT: Duration = Duration::from_secs(300);
const POWEROFF_TIMEOUT: Duration = Duration::from_secs(60);
const PROGRESS_INTERVAL: Duration = Duration::from_secs(30);

const ROOT_PASSWORD: &str = "luigi";
/// SHA-512 crypt of `luigi` with salt `luigisalt`.
const ROOT_HASH: &str =
    "$6$luigisalt$NGXh47a0V7VisE82YI52PK.NDfepcESdt.9zxpVNtiHDl7RLvW7sNZp3rJjyC3xlv.k0paO1Tn0ai1qgWdYoi/";

const DEBIAN_URL: &str = "https://cdimage.debian.org/debian-cd/current/arm64/iso-cd";
const DOWNLOAD_ATTEMPTS: u32 = 6;
const FEDORA_RELEASES: &str = "https://dl.fedoraproject.org/pub/fedora/linux/releases/";

pub const USAGE: &str = "usage: cargo xtask install <alpine|debian|fedora> [--accel <luigi|tcg>] [--smp N] [--memory MIB] [--disk-gb N] [--keep]";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Distro {
    Alpine,
    Debian,
    Fedora,
}

impl Distro {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "alpine" => Some(Distro::Alpine),
            "debian" => Some(Distro::Debian),
            "fedora" => Some(Distro::Fedora),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Distro::Alpine => "alpine",
            Distro::Debian => "debian",
            Distro::Fedora => "fedora",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Distro::Alpine => "Alpine",
            Distro::Debian => "Debian",
            Distro::Fedora => "Fedora",
        }
    }

    fn marker(self) -> &'static str {
        match self {
            Distro::Alpine => "Alpine",
            Distro::Debian => "Debian",
            Distro::Fedora => "Fedora",
        }
    }
}

#[derive(Debug)]
pub struct Args {
    distro: Distro,
    accel: String,
    smp: u32,
    memory_mib: u64,
    disk_gb: u32,
    keep: bool,
}

pub fn parse(args: &[String]) -> Result<Args> {
    let mut distro = None;
    let mut accel = "luigi".to_owned();
    let mut smp = 1;
    let mut memory_mib = 2048;
    let mut disk_gb = 8;
    let mut keep = false;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "alpine" | "debian" | "fedora" if distro.is_none() => {
                distro = Distro::parse(arg);
            }
            "--accel" => {
                let value = it.next().ok_or(USAGE)?;
                if !matches!(value.as_str(), "luigi" | "tcg") {
                    return Err(USAGE.into());
                }
                accel.clone_from(value);
            }
            "--smp" => smp = crate::parse_smp(it.next().ok_or(USAGE)?)?,
            "--memory" => memory_mib = crate::parse_memory_mib(it.next().ok_or(USAGE)?)?,
            "--disk-gb" => {
                let value = it.next().ok_or(USAGE)?;
                let n: u32 = value.parse().map_err(|_| format!("bad --disk-gb value `{value}`"))?;
                if !(1..=4096).contains(&n) {
                    return Err(format!("--disk-gb must be between 1 and 4096: `{value}`"));
                }
                disk_gb = n;
            }
            "--keep" => keep = true,
            _ => return Err(USAGE.into()),
        }
    }
    let distro = distro.ok_or(USAGE)?;
    Ok(Args {
        distro,
        accel,
        smp,
        memory_mib,
        disk_gb,
        keep,
    })
}

struct Media {
    iso: PathBuf,
    kernel: PathBuf,
    initrd: PathBuf,
    extra_disks: Vec<PathBuf>,
    append: String,
}

pub fn install(target_dir: &Path, args: &Args) -> Result {
    let dir = target_dir.join("install").join(args.distro.name());
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let disk = dir.join("disk.qcow2");
    let vars = dir.join("efivars.fd");
    for stale in [&disk, &vars] {
        if stale.exists() {
            fs::remove_file(stale).map_err(|e| format!("cannot remove {}: {e}", stale.display()))?;
        }
    }

    let qemu = target_dir.join("qemu-build/qemu-system-aarch64");
    if !qemu.is_file() {
        return Err(format!(
            "{} not found; run `cargo xtask qemu --release`",
            qemu.display()
        ));
    }
    let media = prepare_media(target_dir, &dir, args.distro)?;
    create_qcow2(&qemu_img(target_dir), &disk, args.disk_gb)?;
    let firmware = firmware::prepare(target_dir, &vars)?;

    println!(
        "installing {} ({} GiB disk, {} MiB RAM, -accel {})",
        args.distro.title(),
        args.disk_gb,
        args.memory_mib,
        args.accel
    );
    let install_log = dir.join("install.log");
    let install_start = Instant::now();
    let mut console = Console::spawn(
        &qemu,
        SpawnOptions {
            kernel: Some(&media.kernel),
            initrd: Some(&media.initrd),
            firmware: Some(&firmware),
            accel: &args.accel,
            append: &media.append,
            smp: args.smp,
            memory_mib: args.memory_mib,
            disks: boot_disks(&disk, &media),
            rng: true,
        },
    )?;
    console.echo = false;
    console.log_to(&install_log)?;
    console.progress_interval = Some(PROGRESS_INTERVAL);

    if let Err(err) = install_distro(&mut console, args.distro) {
        return Err(report_failure(&console, &install_log, "install", &err));
    }
    if let Err(err) = console.wait_exit("installer reboot", INSTALL_TIMEOUT) {
        return Err(report_failure(&console, &install_log, "install", &err));
    }
    let install_elapsed = install_start.elapsed();
    println!(
        "{} installer finished after {:.2?}",
        args.distro.title(),
        install_elapsed
    );

    let boot_log = dir.join("boot.log");
    let boot_start = Instant::now();
    let mut console = Console::spawn(
        &qemu,
        SpawnOptions {
            kernel: None,
            initrd: None,
            firmware: Some(&firmware),
            accel: &args.accel,
            append: "",
            smp: args.smp,
            memory_mib: args.memory_mib,
            disks: vec![Disk::ReadWriteQcow2(&disk)],
            rng: true,
        },
    )?;
    console.echo = false;
    console.log_to(&boot_log)?;
    console.progress_interval = Some(PROGRESS_INTERVAL);

    let boot_result = boot_installed(&mut console, args.distro);
    let boot_elapsed = match boot_result {
        Ok(elapsed) => elapsed,
        Err(err) => return Err(report_failure(&console, &boot_log, "boot", &err)),
    };
    if let Err(err) = console.power_off(POWEROFF_TIMEOUT) {
        return Err(format!(
            "boot poweroff failed: {err}\n--- full serial log: {} ---",
            boot_log.display()
        ));
    }
    println!(
        "install: PASS ({} install {:.2?}, boot {:.2?}, total {:.2?})",
        args.distro.title(),
        install_elapsed,
        boot_elapsed,
        boot_start.elapsed()
    );
    println!("serial logs: {}, {}", install_log.display(), boot_log.display());
    if args.keep {
        println!("kept {}", disk.display());
    } else {
        for path in [&disk, &vars] {
            if let Err(e) = fs::remove_file(path) {
                eprintln!("warning: cannot remove {}: {e}", path.display());
            }
        }
    }
    Ok(())
}

fn boot_disks<'a>(disk: &'a Path, media: &'a Media) -> Vec<Disk<'a>> {
    let mut disks = vec![Disk::ReadWriteQcow2(disk), Disk::ReadOnly(&media.iso)];
    disks.extend(media.extra_disks.iter().map(|path| Disk::ReadOnly(path)));
    disks
}

fn install_distro(console: &mut Console, distro: Distro) -> Result {
    match distro {
        Distro::Alpine => install_alpine(console),
        Distro::Debian | Distro::Fedora => {
            println!("waiting for the {} installer to finish and reboot", distro.title());
            Ok(())
        }
    }
}

fn write_guest_file(console: &mut Console, path: &str, contents: &[u8]) -> Result {
    let encoded = base64_encode(contents);
    let tmp = format!("{path}.b64");
    for (index, chunk) in encoded.as_bytes().chunks(400).enumerate() {
        let chunk = std::str::from_utf8(chunk).map_err(|e| format!("base64 is not UTF-8: {e}"))?;
        let redir = if index == 0 { ">" } else { ">>" };
        let cmd = format!("printf '%s' '{chunk}' {redir} {tmp}");
        let outcome = alpine::run_isolated(console, &cmd, Duration::from_secs(120))?;
        check_step("writing a guest file", &outcome)?;
    }
    let outcome = alpine::run_isolated(console, &format!("base64 -d {tmp} > {path}"), Duration::from_secs(120))?;
    check_step("decoding a guest file", &outcome)
}

fn install_alpine(console: &mut Console) -> Result {
    alpine::log_in(console)?;
    write_guest_file(console, "/root/answer", alpine_answer().as_bytes())?;

    println!("running setup-alpine");
    let setup = alpine::run_isolated(console, "setup-alpine -e -f /root/answer", INSTALL_TIMEOUT)?;
    check_step("setup-alpine", &setup)?;

    println!("running setup-disk on /dev/vda");
    let disk = alpine::run_isolated(
        console,
        "ERASE_DISKS=/dev/vda setup-disk -m sys /dev/vda",
        INSTALL_TIMEOUT,
    )?;
    check_step("setup-disk", &disk)?;

    println!("configuring the installed Alpine system for ttyAMA0");
    write_guest_file(console, "/root/patch.sh", ALPINE_PATCH.as_bytes())?;
    let patched = alpine::run_isolated(console, "sh /root/patch.sh", COMMAND_TIMEOUT)?;
    check_step("configuring the installed Alpine system", &patched)?;

    console.send("sync; reboot -f")?;
    Ok(())
}

fn boot_installed(console: &mut Console, distro: Distro) -> Result<Duration> {
    let offset = console.wait_until(BOOT_TIMEOUT, "login prompt", |text| find_login_prompt(text, 0))?;
    let boot_elapsed = console.start.elapsed();
    println!(
        "{} booted to the serial login prompt in {:.2?}",
        distro.title(),
        boot_elapsed
    );
    log_in_root(console, offset, LOGIN_TIMEOUT)?;

    let command = "uname -m; cat /etc/os-release; systemctl is-system-running || rc-status";
    let deadline = Instant::now() + Duration::from_secs(120);
    let output = loop {
        let outcome = alpine::run_isolated(console, command, COMMAND_TIMEOUT)?;
        let text = outcome.output;
        let healthy = text.contains("PRETTY_NAME=")
            && text
                .lines()
                .any(|line| line.trim() == "running" || line.trim().starts_with("Runlevel:"));
        if healthy || Instant::now() >= deadline {
            break text;
        }
        println!("system is still starting; checking again in 5 s");
        thread::sleep(Duration::from_secs(5));
    };
    println!("{}", output.trim());
    if !output.lines().any(|line| line.trim() == "aarch64") {
        return Err(format!(
            "uname -m did not print aarch64:\n{}",
            tail_bytes(&output, 2000)
        ));
    }
    if !output.contains("PRETTY_NAME=") || !output.contains(distro.marker()) {
        return Err(format!(
            "/etc/os-release does not identify {}:\n{}",
            distro.title(),
            tail_bytes(&output, 2000)
        ));
    }
    if !output
        .lines()
        .any(|line| line.trim() == "running" || line.trim().starts_with("Runlevel:"))
    {
        return Err(format!(
            "{} is not running (`systemctl is-system-running || rc-status`):\n{}",
            distro.title(),
            tail_bytes(&output, 2000)
        ));
    }
    Ok(boot_elapsed)
}

fn find_login_prompt(text: &str, from: usize) -> Option<usize> {
    let slice = text.get(from..)?;
    let lower = slice.to_ascii_lowercase();
    let mut search = 0;
    while let Some(rel) = lower[search..].find("login:") {
        let pos = search + rel;
        let line_start = slice[..pos].rfind(['\n', '\r']).map_or(0, |i| i + 1);
        let line_end = slice[pos..].find(['\r', '\n']).map_or(slice.len(), |i| pos + i);
        let line = slice[line_start..line_end].trim();
        if line.ends_with("login:") {
            return Some(from + line_end);
        }
        search = pos + "login:".len();
    }
    None
}

fn log_in_root(console: &mut Console, offset: usize, timeout: Duration) -> Result {
    console.send("root")?;
    let password = console.wait_for(offset, "Password:", timeout)?;
    console.send(ROOT_PASSWORD)?;
    console.wait_for(password, "# ", timeout)?;
    Ok(())
}

fn check_step(name: &str, outcome: &alpine::Outcome) -> Result {
    if outcome.status == 0 {
        return Ok(());
    }
    let text = outcome.output.trim();
    if text.is_empty() {
        Err(format!("{name} exited with status {}", outcome.status))
    } else {
        Err(format!(
            "{name} exited with status {}:\n{}",
            outcome.status,
            tail_bytes(text, 1500)
        ))
    }
}

fn report_failure(console: &Console, log_path: &Path, stage: &str, err: &str) -> String {
    let tail = last_lines(&console.transcript, 40);
    format!(
        "{stage} failed: {}\n--- last 40 serial lines ---\n{tail}\n--- full serial log: {} ---",
        tail_bytes(err, 2000),
        log_path.display()
    )
}

fn last_lines(text: &str, count: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(count)..].join("\n")
}

fn tail_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

fn prepare_media(target_dir: &Path, install_dir: &Path, distro: Distro) -> Result<Media> {
    match distro {
        Distro::Alpine => {
            println!("checking the Alpine ISO in {}/alpine", target_dir.display());
            let (iso, kernel, initrd) = alpine::fetch(&target_dir.join("alpine"))?;
            Ok(Media {
                iso,
                kernel,
                initrd,
                extra_disks: Vec::new(),
                append: alpine::APPEND.into(),
            })
        }
        Distro::Debian => prepare_debian(target_dir, install_dir),
        Distro::Fedora => prepare_fedora(target_dir, install_dir),
    }
}

fn prepare_debian(target_dir: &Path, install_dir: &Path) -> Result<Media> {
    println!("fetching Debian SHA256SUMS from {DEBIAN_URL}");
    let sums = http_get(&format!("{DEBIAN_URL}/SHA256SUMS"))?;
    let (filename, hash) =
        parse_debian_sha256sums(&sums).ok_or_else(|| format!("no arm64 netinst entry in {DEBIAN_URL}/SHA256SUMS"))?;
    let dir = target_dir.join("debian");
    let iso = dir.join(&filename);
    println!("checking Debian installer {filename}");
    download_verified(&format!("{DEBIAN_URL}/{filename}"), &iso, &hash)?;

    let listing = list_iso(&iso)?;
    let (vmlinuz, initrd) = find_debian_boot_files(&listing).ok_or_else(|| {
        format!(
            "cannot find install.a64/vmlinuz and install.a64/initrd.gz inside {}",
            iso.display()
        )
    })?;
    let boot_dir = dir.join("boot");
    extract_from_iso(&iso, &boot_dir, &[vmlinuz.clone(), initrd.clone()])?;
    let initrd_mod = install_dir.join("initrd-preseeded.gz");
    let cpio = cpio_newc(&[("preseed.cfg", debian_preseed().as_bytes())]);
    append_gzip(&boot_dir.join(initrd), &initrd_mod, &cpio)?;
    Ok(Media {
        iso,
        kernel: boot_dir.join(vmlinuz),
        initrd: initrd_mod,
        extra_disks: Vec::new(),
        append: "auto=true priority=critical console=ttyAMA0,115200 file=/preseed.cfg preseed/file=/preseed.cfg".into(),
    })
}

fn prepare_fedora(target_dir: &Path, install_dir: &Path) -> Result<Media> {
    println!("fetching Fedora release list");
    let releases = http_get(FEDORA_RELEASES)?;
    let version = latest_fedora_release(&releases).ok_or("no Fedora release directory found")?;
    let base = format!("https://dl.fedoraproject.org/pub/fedora/linux/releases/{version}/Server/aarch64/iso");
    println!("fetching the Fedora {version} Server arm64 ISO listing");
    let listing = http_get(&format!("{base}/"))?;
    let links = parse_hrefs(&listing);
    let iso_name = find_fedora_iso(&links, &version)
        .ok_or_else(|| format!("no Fedora Server netinst aarch64 ISO for release {version} in {base}/"))?;
    let checksum_name = find_fedora_checksum(&links, &version)
        .ok_or_else(|| format!("no Fedora Server CHECKSUM for release {version} in {base}/"))?;
    let checksum_text = http_get(&format!("{base}/{checksum_name}"))?;
    let hash = parse_fedora_checksum(&checksum_text, &iso_name)
        .ok_or_else(|| format!("{iso_name} is not in {checksum_name}"))?;

    let dir = target_dir.join("fedora");
    let iso = dir.join(&iso_name);
    println!("checking Fedora installer {iso_name}");
    // The image comes from a mirror near the user; its hash came from the Fedora server itself.
    let mirror = base.replace("https://dl.fedoraproject.org/", "https://download.fedoraproject.org/");
    download_verified(&format!("{mirror}/{iso_name}"), &iso, &hash)?;

    let iso_listing = list_iso(&iso)?;
    let (vmlinuz, initrd) = find_pxeboot_files(&iso_listing)
        .ok_or_else(|| format!("cannot find pxeboot vmlinuz/initrd.img inside {}", iso.display()))?;
    let boot_dir = dir.join("boot");
    extract_from_iso(&iso, &boot_dir, &[vmlinuz.clone(), initrd.clone()])?;
    let label = iso_volume_label(&iso)?;

    let ks = fedora_kickstart(&format!(
        "https://dl.fedoraproject.org/pub/fedora/linux/releases/{version}/Server/aarch64/os/"
    ));
    let oemdrv = install_dir.join("oemdrv.img");
    make_oemdrv(&ks, &oemdrv, install_dir)?;
    Ok(Media {
        iso,
        kernel: boot_dir.join(vmlinuz),
        initrd: boot_dir.join(initrd),
        extra_disks: vec![oemdrv],
        append: format!("inst.text inst.ks=hd:LABEL=OEMDRV:/ks.cfg inst.stage2=hd:LABEL={label} console=ttyAMA0"),
    })
}

fn http_get(url: &str) -> Result<String> {
    let output = Command::new("curl")
        .args(["-fsSL"])
        .arg(url)
        .output()
        .map_err(|e| format!("cannot run curl: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "curl {url} failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout).map_err(|e| format!("{url} returned non-UTF-8: {e}"))
}

fn sha256_file(path: &Path) -> Result<String> {
    let output = Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|e| format!("cannot run sha256sum: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "sha256sum failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_owned())
}

pub(crate) fn download_verified(url: &str, dest: &Path, expected: &str) -> Result {
    if dest.is_file() {
        let actual = sha256_file(dest)?;
        if actual != expected {
            return Err(format!(
                "{} has SHA-256 `{actual}`, expected {expected}; remove it to download it again",
                dest.display()
            ));
        }
        return Ok(());
    }
    create_parent(dest)?;
    let name = dest.file_name().unwrap_or_default().to_string_lossy();
    let part = dest.with_file_name(format!("{name}.part"));
    // Large images from busy servers get cut off, so continue the partial file. The hash check covers the result.
    let mut attempt = 1;
    while let Err(e) = run_tool(
        Command::new("curl")
            .args(["-fL", "--progress-bar", "-C", "-", "-o"])
            .arg(&part)
            .arg(url),
    ) {
        if attempt == DOWNLOAD_ATTEMPTS {
            return Err(e);
        }
        attempt += 1;
        println!("download interrupted; attempt {attempt} of {DOWNLOAD_ATTEMPTS}");
        thread::sleep(Duration::from_secs(3));
    }
    let actual = sha256_file(&part)?;
    if actual != expected {
        let _ = fs::remove_file(&part);
        return Err(format!(
            "{} has SHA-256 `{actual}`, expected {expected}",
            part.display()
        ));
    }
    fs::rename(&part, dest).map_err(|e| format!("cannot rename {}: {e}", part.display()))
}

fn list_iso(iso: &Path) -> Result<String> {
    let output = Command::new("bsdtar")
        .arg("-tf")
        .arg(iso)
        .output()
        .map_err(|e| format!("cannot run bsdtar: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "bsdtar -tf {} failed: {}",
            iso.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn extract_from_iso(iso: &Path, dir: &Path, files: &[String]) -> Result {
    if dir.exists() {
        fs::remove_dir_all(dir).map_err(|e| format!("cannot clear {}: {e}", dir.display()))?;
    }
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let mut cmd = Command::new("bsdtar");
    cmd.arg("-C").arg(dir).arg("-xf").arg(iso).args(files);
    run_tool(&mut cmd)
}

fn append_gzip(src: &Path, dst: &Path, data: &[u8]) -> Result {
    create_parent(dst)?;
    // Files from an ISO are read-only, and `fs::copy` would keep that mode.
    let mut out = File::create(dst).map_err(|e| format!("cannot create {}: {e}", dst.display()))?;
    File::open(src)
        .and_then(|mut f| io::copy(&mut f, &mut out))
        .map_err(|e| format!("cannot copy {} to {}: {e}", src.display(), dst.display()))?;
    let mut child = Command::new("gzip")
        .args(["-n", "-c"])
        .stdin(Stdio::piped())
        .stdout(Stdio::from(out))
        .spawn()
        .map_err(|e| format!("cannot run gzip: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("missing gzip stdin")?;
    stdin
        .write_all(data)
        .map_err(|e| format!("cannot write to gzip: {e}"))?;
    drop(stdin);
    let status = child.wait().map_err(|e| format!("waiting for gzip failed: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("gzip failed appending preseed to {}", dst.display()))
    }
}

fn iso_volume_label(iso: &Path) -> Result<String> {
    let mut file = File::open(iso).map_err(|e| format!("cannot open {}: {e}", iso.display()))?;
    file.seek(SeekFrom::Start(16 * 2048))
        .map_err(|e| format!("cannot seek in {}: {e}", iso.display()))?;
    let mut sector = [0u8; 2048];
    file.read_exact(&mut sector)
        .map_err(|e| format!("cannot read ISO volume descriptor from {}: {e}", iso.display()))?;
    parse_iso_volume_id(&sector).ok_or_else(|| format!("no ISO9660 primary volume descriptor in {}", iso.display()))
}

pub(crate) fn qemu_img(target_dir: &Path) -> PathBuf {
    let built = target_dir.join("qemu-build/qemu-img");
    if built.is_file() {
        built
    } else {
        PathBuf::from("qemu-img")
    }
}

pub(crate) fn create_qcow2(qemu_img: &Path, disk: &Path, gb: u32) -> Result {
    create_parent(disk)?;
    let mut cmd = Command::new(qemu_img);
    cmd.arg("create").arg("-f").arg("qcow2").arg(disk).arg(format!("{gb}G"));
    run_tool(&mut cmd)
}

fn tool_exists(name: &str) -> bool {
    env::var_os("PATH").is_some_and(|paths| {
        env::split_paths(&paths).any(|dir| {
            dir.join(name)
                .metadata()
                .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                .unwrap_or(false)
        })
    })
}

fn make_oemdrv(ks: &str, img: &Path, dir: &Path) -> Result {
    if img.exists() {
        fs::remove_file(img).map_err(|e| format!("cannot remove {}: {e}", img.display()))?;
    }
    let ks_path = dir.join("ks.cfg");
    fs::write(&ks_path, ks).map_err(|e| format!("cannot write {}: {e}", ks_path.display()))?;
    if tool_exists("mformat") && tool_exists("mcopy") {
        let file = File::create(img).map_err(|e| format!("cannot create {}: {e}", img.display()))?;
        file.set_len(2 << 20)
            .map_err(|e| format!("cannot size {}: {e}", img.display()))?;
        let mut format = Command::new("mformat");
        format.arg("-i").arg(img).args(["-v", "OEMDRV", "::"]);
        run_tool(&mut format)?;
        let mut copy = Command::new("mcopy");
        copy.args(["-o", "-i"]).arg(img).arg(&ks_path).arg("::ks.cfg");
        return run_tool(&mut copy);
    }
    let staging = dir.join("oemdrv-stage");
    if staging.exists() {
        fs::remove_dir_all(&staging).map_err(|e| format!("cannot clear {}: {e}", staging.display()))?;
    }
    fs::create_dir_all(&staging).map_err(|e| format!("cannot create {}: {e}", staging.display()))?;
    fs::write(staging.join("ks.cfg"), ks).map_err(|e| format!("cannot write kickstart: {e}"))?;
    if tool_exists("xorriso") {
        let mut cmd = Command::new("xorriso");
        cmd.current_dir(&staging)
            .args(["-as", "mkisofs", "-V", "OEMDRV", "-o"])
            .arg(img)
            .arg("ks.cfg");
        return run_tool(&mut cmd);
    }
    if tool_exists("genisoimage") {
        let mut cmd = Command::new("genisoimage");
        cmd.current_dir(&staging)
            .args(["-quiet", "-V", "OEMDRV", "-o"])
            .arg(img)
            .arg("ks.cfg");
        return run_tool(&mut cmd);
    }
    if tool_exists("bsdtar") {
        let mut cmd = Command::new("bsdtar");
        cmd.current_dir(&staging)
            .args(["--format=iso9660", "--options", "iso9660:volume-id=OEMDRV", "-cf"])
            .arg(img)
            .arg("ks.cfg");
        return run_tool(&mut cmd);
    }
    Err(
        "no tool to create the OEMDRV kickstart image; install mtools (mformat/mcopy), xorriso, genisoimage or libarchive-tools (bsdtar)"
            .into(),
    )
}

fn alpine_answer() -> String {
    [
        r#"KEYMAPOPTS="us us""#,
        r#"HOSTNAMEOPTS="-n alpine""#,
        "INTERFACESOPTS=\"auto lo\niface lo inet loopback\n\nauto eth0\niface eth0 inet dhcp\n\"",
        r#"DNSOPTS="-d localdomain 10.0.2.3""#,
        r#"TIMEZONEOPTS="-z UTC""#,
        r#"PROXYOPTS="none""#,
        r#"APKREPOSOPTS="-1""#,
        r#"SSHDOPTS="-c none""#,
        r#"NTPOPTS="-c busybox""#,
        r#"DISKOPTS="""#,
    ]
    .join("\n")
        + "\n"
}

/// Patches the installed Alpine root: root password, ttyAMA0 getty and kernel console.
const ALPINE_PATCH: &str = r#"set -e
patch_grub() {
  [ -f "$1" ] || return 0
  sed -i '/console=ttyAMA0/! s/^\([[:space:]]*linux[[:space:]].*\)$/\1 console=ttyAMA0/' "$1"
}
patch_root() {
  root="$1"
  grep -q '^ttyAMA0::' "$root/etc/inittab" || printf '%s\n' 'ttyAMA0::respawn:/sbin/getty -L 115200 ttyAMA0 vt100' >> "$root/etc/inittab"
  if [ -f "$root/etc/securetty" ]; then
    grep -qx ttyAMA0 "$root/etc/securetty" || echo ttyAMA0 >> "$root/etc/securetty"
  fi
  sed -i 's|^root:[^:]*:|root:$6$luigisalt$NGXh47a0V7VisE82YI52PK.NDfepcESdt.9zxpVNtiHDl7RLvW7sNZp3rJjyC3xlv.k0paO1Tn0ai1qgWdYoi/:|' "$root/etc/shadow"
  if [ -f "$root/boot/extlinux.conf" ]; then
    sed -i '/console=ttyAMA0/! s/^\([[:space:]]*APPEND[[:space:]].*\)$/\1 console=ttyAMA0/' "$root/boot/extlinux.conf"
  fi
  if [ -f "$root/etc/default/grub" ]; then
    if grep -q '^GRUB_CMDLINE_LINUX_DEFAULT=' "$root/etc/default/grub"; then
      sed -i 's|^GRUB_CMDLINE_LINUX_DEFAULT=.*|GRUB_CMDLINE_LINUX_DEFAULT="console=ttyAMA0"|' "$root/etc/default/grub"
    else
      echo 'GRUB_CMDLINE_LINUX_DEFAULT="console=ttyAMA0"' >> "$root/etc/default/grub"
    fi
  fi
  patch_grub "$root/boot/grub/grub.cfg"
}
mkdir -p /mnt /mnt2
found=1
for p in /dev/vda*; do
  [ -b "$p" ] || continue
  if mount "$p" /mnt 2>/dev/null; then
    if [ -f /mnt/etc/os-release ] && grep -qi alpine /mnt/etc/os-release; then
      patch_root /mnt
      umount /mnt
      found=0
      break
    fi
    umount /mnt
  fi
done
if [ "$found" -ne 0 ]; then
  echo 'installed Alpine root not found' >&2
  exit 1
fi
for p in /dev/vda*; do
  [ -b "$p" ] || continue
  if mount -o ro "$p" /mnt2 2>/dev/null; then
    if [ -f /mnt2/grub/grub.cfg ]; then
      umount /mnt2
      mount "$p" /mnt2
      patch_grub /mnt2/grub/grub.cfg
      umount /mnt2
    elif [ -f /mnt2/boot/grub/grub.cfg ]; then
      umount /mnt2
      mount "$p" /mnt2
      patch_grub /mnt2/boot/grub/grub.cfg
      umount /mnt2
    else
      umount /mnt2
    fi
  fi
done
"#;

/// The recipe has no swap: Debian's `atomic` one gives the root partition the whole disk and then fails to add swap.
fn debian_preseed() -> String {
    format!(
        r#"d-i passwd/root-login boolean true
d-i passwd/root-password-crypted password {ROOT_HASH}
d-i passwd/make-user boolean false

d-i debian-installer/locale string en_US.UTF-8
d-i keyboard-configuration/xkb-keymap select us

d-i netcfg/choose_interface select auto
d-i netcfg/dhcp_timeout string 120
d-i netcfg/get_hostname string luigi
d-i netcfg/get_domain string localdomain

d-i mirror/country string manual
d-i mirror/http/hostname string deb.debian.org
d-i mirror/http/directory string /debian
d-i mirror/http/proxy string
d-i apt-setup/use_mirror boolean true
d-i apt-setup/cdrom/set-first boolean false
d-i apt-setup/cdrom/set-next boolean false
d-i apt-setup/cdrom/set-failed boolean false
d-i apt-setup/non-free boolean false
d-i apt-setup/contrib boolean false
d-i apt-setup/non-free-firmware boolean false
d-i cdrom-detect/eject boolean false

d-i clock-setup/utc boolean true
d-i time/zone string UTC
d-i clock-setup/ntp boolean true

d-i partman-auto/disk string /dev/vda
d-i partman-auto/method string regular
d-i partman-auto/expert_recipe string efi-root :: \
  538 538 1075 free $iflabel{{ gpt }} $reusemethod{{ }} method{{ efi }} format{{ }} . \
  1000 10000 -1 ext4 method{{ format }} format{{ }} use_filesystem{{ }} filesystem{{ ext4 }} mountpoint{{ / }} .
d-i partman-auto/choose_recipe select efi-root
d-i partman-basicfilesystems/no_swap boolean false
d-i partman-lvm/device_remove_lvm boolean true
d-i partman-md/device_remove_md boolean true
d-i partman-partitioning/confirm_write_new_label boolean true
d-i partman/choose_partition select finish
d-i partman/confirm boolean true
d-i partman/confirm_nooverwrite boolean true
d-i partman-efi/non_efi_system boolean false

d-i base-installer/install-recommends boolean false
d-i base-installer/kernel/image string linux-image-arm64
d-i pkgsel/install-recommends boolean false
d-i pkgsel/upgrade select none
popularity-contest popularity-contest/participate boolean false
tasksel tasksel/first multiselect standard

d-i grub-installer/only_debian boolean true
d-i grub-installer/with_other_os boolean true
d-i grub-installer/bootdev string /dev/vda
d-i grub-installer/force-efi-extra-removable boolean true
d-i debian-installer/serial-console boolean true
d-i debian-installer/serial-console/console-ttyAMA0 boolean true
d-i debian-installer/add-kernel-opts string console=ttyAMA0

d-i finish-install/reboot_in_progress note
"#
    )
}

fn fedora_kickstart(url: &str) -> String {
    format!(
        r#"text
eula --agreed
lang en_US.UTF-8
keyboard us
timezone UTC --utc
network --bootproto=dhcp --device=link --activate --hostname=luigi
rootpw --iscrypted {ROOT_HASH}
ignoredisk --only-use=vda
zerombr
clearpart --all --initlabel --disklabel=gpt --drives=vda
part /boot/efi --fstype="efi" --size=600 --fsoptions="umask=0077,shortname=winnt"
part / --fstype="ext4" --size=2048 --grow
bootloader --append="console=ttyAMA0"
url --url="{url}"
skipx
firstboot --disable
selinux --permissive
firewall --disabled
services --disabled="sshd"
reboot
%packages
@core
%end
"#
    )
}

fn parse_hrefs(html: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = html;
    while let Some(index) = rest.find("href=") {
        rest = &rest[index + "href=".len()..];
        let Some(quote) = rest.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            continue;
        };
        rest = &rest[quote.len_utf8()..];
        let Some(end) = rest.find(quote) else {
            break;
        };
        let href = &rest[..end];
        rest = &rest[end + 1..];
        if !href.starts_with('#') && !href.starts_with('?') && !href.contains("://") {
            let trimmed = href.trim_start_matches('/').trim_end_matches('/');
            if !trimmed.is_empty() && trimmed != ".." {
                out.push(trimmed.to_owned());
            }
        }
    }
    out
}

fn latest_fedora_release(html: &str) -> Option<String> {
    parse_hrefs(html)
        .into_iter()
        .filter(|name| name.chars().all(|c| c.is_ascii_digit()) && !name.is_empty())
        .filter_map(|name| name.parse::<u32>().ok().map(|n| (n, name)))
        .max_by_key(|(n, _)| *n)
        .map(|(_, name)| name)
}

fn find_fedora_iso(links: &[String], version: &str) -> Option<String> {
    let needle = format!("-{version}-");
    links
        .iter()
        .find(|name| {
            name.ends_with(".iso")
                && name.contains("Server-netinst-aarch64-")
                && name.contains(&needle)
                && !name.contains('/')
        })
        .cloned()
}

fn find_fedora_checksum(links: &[String], version: &str) -> Option<String> {
    let needle = format!("-{version}-");
    links
        .iter()
        .find(|name| {
            name.ends_with("-CHECKSUM")
                && name.contains("Server-")
                && name.contains("aarch64")
                && name.contains(&needle)
                && !name.contains('/')
        })
        .cloned()
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit())
}

fn parse_fedora_checksum(text: &str, filename: &str) -> Option<String> {
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("SHA256 (")
            && let Some((name, hash)) = rest.split_once(") = ")
            && name.trim() == filename
        {
            let hash = hash.trim().to_ascii_lowercase();
            if is_sha256_hex(&hash) {
                return Some(hash);
            }
        }
        let mut fields = line.split_whitespace();
        if let (Some(hash), Some(name)) = (fields.next(), fields.next())
            && name.trim_start_matches('*') == filename
        {
            let hash = hash.to_ascii_lowercase();
            if is_sha256_hex(&hash) {
                return Some(hash);
            }
        }
    }
    None
}

fn parse_debian_sha256sums(text: &str) -> Option<(String, String)> {
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let (Some(hash), Some(name)) = (fields.next(), fields.next()) else {
            continue;
        };
        let hash = hash.to_ascii_lowercase();
        let name = name.trim_start_matches('*');
        if is_sha256_hex(&hash) && name.ends_with("-arm64-netinst.iso") {
            return Some((name.to_owned(), hash));
        }
    }
    None
}

fn find_debian_boot_files(listing: &str) -> Option<(String, String)> {
    let mut pairs = Vec::new();
    let paths: Vec<String> = listing
        .lines()
        .map(|line| line.trim().trim_start_matches("./").to_owned())
        .filter(|line| !line.is_empty())
        .collect();
    for kernel in &paths {
        if !kernel.ends_with("/vmlinuz") {
            continue;
        }
        let Some(dir) = kernel.rsplit_once('/').map(|(dir, _)| dir) else {
            continue;
        };
        if !dir.starts_with("install") {
            continue;
        }
        let initrd = format!("{dir}/initrd.gz");
        if paths.iter().any(|path| path == &initrd) {
            pairs.push((kernel.clone(), initrd));
        }
    }
    pairs
        .iter()
        .find(|(kernel, _)| kernel.contains("a64") || kernel.contains("arm64"))
        .or_else(|| pairs.first())
        .cloned()
}

fn find_pxeboot_files(listing: &str) -> Option<(String, String)> {
    let paths: Vec<String> = listing
        .lines()
        .map(|line| line.trim().trim_start_matches("./").to_owned())
        .collect();
    let kernel = paths.iter().find(|path| path.ends_with("images/pxeboot/vmlinuz"))?;
    let initrd = paths.iter().find(|path| path.ends_with("images/pxeboot/initrd.img"))?;
    Some((kernel.clone(), initrd.clone()))
}

fn parse_iso_volume_id(sector: &[u8]) -> Option<String> {
    if sector.len() < 2048 || sector[0] != 1 || &sector[1..6] != b"CD001" {
        return None;
    }
    let id = std::str::from_utf8(&sector[40..72]).ok()?.trim_end_matches([' ', '\0']);
    if id.is_empty() { None } else { Some(id.to_owned()) }
}

fn cpio_newc(entries: &[(&str, &[u8])]) -> Vec<u8> {
    fn header(name_len: usize, size: usize, mode: u32, ino: u32, nlink: u32) -> String {
        format!(
            "070701{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
            ino, mode, 0, 0, nlink, 0, size, 0, 0, 0, 0, name_len, 0
        )
    }
    fn pad(out: &mut Vec<u8>) {
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }
    let mut out = Vec::new();
    for (index, (name, data)) in entries.iter().enumerate() {
        let name = name.as_bytes();
        out.extend_from_slice(header(name.len() + 1, data.len(), 0o100644, index as u32 + 1, 1).as_bytes());
        out.extend_from_slice(name);
        out.push(0);
        pad(&mut out);
        out.extend_from_slice(data);
        pad(&mut out);
    }
    let trailer = b"TRAILER!!!";
    out.extend_from_slice(header(trailer.len() + 1, 0, 0, 0, 1).as_bytes());
    out.extend_from_slice(trailer);
    out.push(0);
    pad(&mut out);
    out
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_distro_and_options() {
        let parsed = parse(&args(&[
            "debian",
            "--accel",
            "tcg",
            "--smp",
            "4",
            "--memory",
            "4096",
            "--disk-gb",
            "12",
            "--keep",
        ]))
        .unwrap();
        assert_eq!(parsed.distro, Distro::Debian);
        assert_eq!(parsed.accel, "tcg");
        assert_eq!(parsed.smp, 4);
        assert_eq!(parsed.memory_mib, 4096);
        assert_eq!(parsed.disk_gb, 12);
        assert!(parsed.keep);

        let default = parse(&args(&["alpine"])).unwrap();
        assert_eq!(default.distro, Distro::Alpine);
        assert_eq!(default.accel, "luigi");
        assert_eq!(default.smp, 1);
        assert_eq!(default.memory_mib, 2048);
        assert_eq!(default.disk_gb, 8);
        assert!(!default.keep);
    }

    #[test]
    fn rejects_bad_install_arguments() {
        for bad in [
            &[][..],
            &["ubuntu"],
            &["alpine", "debian"],
            &["alpine", "--accel", "kvm"],
            &["alpine", "--smp", "0"],
            &["alpine", "--memory", "0"],
            &["alpine", "--disk-gb", "0"],
            &["alpine", "--disk-gb", "abc"],
            &["alpine", "--unknown"],
            &["--keep"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn generates_alpine_answer_file() {
        let text = alpine_answer();
        assert!(text.contains(r#"KEYMAPOPTS="us us""#));
        assert!(text.contains(r#"HOSTNAMEOPTS="-n alpine""#));
        assert!(text.contains("iface eth0 inet dhcp"));
        assert!(text.contains(r#"DISKOPTS="""#));
    }

    #[test]
    fn generates_debian_preseed() {
        let text = debian_preseed();
        assert!(text.contains("d-i partman-auto/disk string /dev/vda"));
        assert!(text.contains("d-i grub-installer/force-efi-extra-removable boolean true"));
        assert!(text.contains("d-i debian-installer/add-kernel-opts string console=ttyAMA0"));
        assert!(text.contains(ROOT_HASH));
        assert!(text.contains("d-i finish-install/reboot_in_progress note"));
    }

    #[test]
    fn generates_fedora_kickstart() {
        let text = fedora_kickstart("https://dl.fedoraproject.org/pub/fedora/linux/releases/43/Server/aarch64/os/");
        assert!(text.contains("text\n"));
        assert!(text.contains("rootpw --iscrypted $6$"));
        assert!(text.contains("bootloader --append=\"console=ttyAMA0\""));
        assert!(text.contains("clearpart --all --initlabel --disklabel=gpt --drives=vda"));
        assert!(text.contains("@core"));
        assert!(text.contains("/releases/43/Server/aarch64/os/"));
        assert!(text.contains("reboot\n"));
    }

    #[test]
    fn writes_newc_cpio() {
        let archive = cpio_newc(&[("preseed.cfg", b"hello")]);
        assert_eq!(archive.len() % 4, 0);
        assert_eq!(&archive[..6], b"070701");
        assert_eq!(&archive[6..14], b"00000001");
        assert_eq!(&archive[14..22], b"000081a4");
        assert_eq!(&archive[54..62], b"00000005");
        assert_eq!(&archive[94..102], b"0000000c");
        assert_eq!(&archive[110..122], b"preseed.cfg\0");
        assert_eq!(&archive[122..124], &[0, 0]);
        assert_eq!(&archive[124..129], b"hello");
        assert_eq!(&archive[129..132], &[0, 0, 0]);
        let trailer = &archive[132..];
        assert_eq!(trailer.len() % 4, 0);
        assert_eq!(&trailer[..6], b"070701");
        assert_eq!(&trailer[110..121], b"TRAILER!!!\0");
    }

    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"hello"), "aGVsbG8=");
    }

    #[test]
    fn parses_debian_sha256sums() {
        let sums = "\
# comment
0000000000000000000000000000000000000000000000000000000000000000  debian-13.0.0-arm64-DVD-1.iso
abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789  debian-13.1.0-arm64-netinst.iso
";
        assert_eq!(
            parse_debian_sha256sums(sums),
            Some((
                "debian-13.1.0-arm64-netinst.iso".into(),
                "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".into()
            ))
        );
        assert!(parse_debian_sha256sums("not a checksum line\n").is_none());
        assert!(
            parse_debian_sha256sums(
                "0000000000000000000000000000000000000000000000000000000000000000  amd64-netinst.iso"
            )
            .is_none()
        );
    }

    #[test]
    fn parses_fedora_release_listing() {
        let html = r#"<a href="../">../</a><a href="42/">42/</a><a href="43/">43/</a><a href="99-rc/">x</a>"#;
        assert_eq!(latest_fedora_release(html).as_deref(), Some("43"));
        let links = parse_hrefs(html);
        assert!(links.contains(&"43".to_owned()));
        assert!(!links.contains(&"../".to_owned()));
    }

    #[test]
    fn finds_fedora_files() {
        let html = r#"<a href="Fedora-Server-43-1.1-aarch64-CHECKSUM">x</a>
<a href="Fedora-Server-netinst-aarch64-43-1.1.iso">x</a>
<a href="Fedora-Server-dvd-aarch64-43-1.1.iso">x</a>"#;
        let links = parse_hrefs(html);
        assert_eq!(
            find_fedora_iso(&links, "43").as_deref(),
            Some("Fedora-Server-netinst-aarch64-43-1.1.iso")
        );
        assert_eq!(
            find_fedora_checksum(&links, "43").as_deref(),
            Some("Fedora-Server-43-1.1-aarch64-CHECKSUM")
        );
    }

    #[test]
    fn parses_fedora_checksum_file() {
        let text = "\
# comment
SHA256 (Fedora-Server-netinst-aarch64-43-1.1.iso) = ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef0123456789
";
        assert_eq!(
            parse_fedora_checksum(text, "Fedora-Server-netinst-aarch64-43-1.1.iso").as_deref(),
            Some("abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789")
        );
        assert!(parse_fedora_checksum(text, "other.iso").is_none());
    }

    #[test]
    fn finds_debian_and_fedora_boot_files() {
        let listing = "\
.disk/info
install.a64/initrd.gz
install.a64/vmlinuz
pool/main/
";
        assert_eq!(
            find_debian_boot_files(listing),
            Some(("install.a64/vmlinuz".into(), "install.a64/initrd.gz".into()))
        );
        let fedora = "\
./EFI/BOOT/grub.cfg
./images/pxeboot/vmlinuz
./images/pxeboot/initrd.img
";
        assert_eq!(
            find_pxeboot_files(fedora),
            Some(("images/pxeboot/vmlinuz".into(), "images/pxeboot/initrd.img".into()))
        );
    }

    #[test]
    fn parses_iso_volume_id() {
        let mut sector = [0u8; 2048];
        sector[0] = 1;
        sector[1..6].copy_from_slice(b"CD001");
        let label = b"Fedora-S-43-1-1-aarch64";
        sector[40..40 + label.len()].copy_from_slice(label);
        sector[40 + label.len()] = b' ';
        assert_eq!(parse_iso_volume_id(&sector).as_deref(), Some("Fedora-S-43-1-1-aarch64"));
        assert!(parse_iso_volume_id(&[0u8; 2048]).is_none());
    }

    #[test]
    fn finds_login_prompt_and_reports_last_lines() {
        let text = "booting\r\nAlpine Linux\r\nalpine login: ";
        let end = find_login_prompt(text, 0).unwrap();
        assert_eq!(end, text.len());
        assert!(find_login_prompt("login: not at end\r\n", 0).is_none());
        let numbered: String = (0..100).map(|i| format!("line {i}\n")).collect();
        let tail = last_lines(&numbered, 40);
        assert!(tail.starts_with("line 60\n"));
        assert!(tail.ends_with("line 99"));
        assert_eq!(tail.lines().count(), 40);
    }
}
