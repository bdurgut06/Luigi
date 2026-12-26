//! `cargo xtask qemu [--release]`: build `qemu-system-aarch64` with `accel/luigi`.

use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{Profile, Result, build, run_tool};

/// The `configure` arguments of the build directory, written once `configure` has succeeded.
const CONFIGURE_STAMP: &str = "luigi-configure.stamp";
/// The `libluigi.a` that the QEMU binary was last linked with.
const LINK_STAMP: &str = "luigi-link.stamp";

pub fn qemu(root: &Path, target_dir: &Path, profile: Profile) -> Result {
    build(profile)?;

    let qemu_src = target_dir.join("qemu-src");
    let qemu_build = target_dir.join("qemu-build");
    let inc_dir = target_dir.join("luigi").join("include");
    let lib_dir = target_dir.join(profile.dir());

    if !qemu_src.is_dir() {
        return Err(format!(
            "{} not found; extract QEMU 10.2.0 (see qemu/VERSION) and apply qemu/patches/*.patch",
            qemu_src.display()
        ));
    }

    let args = configure_args(&inc_dir, &lib_dir);
    let wanted = stamp_text(&args);
    let stamp = qemu_build.join(CONFIGURE_STAMP);
    let has_ninja = qemu_build.join("build.ninja").is_file();
    if needs_configure(has_ninja, fs::read_to_string(&stamp).ok().as_deref(), &wanted) {
        fs::create_dir_all(&qemu_build).map_err(|e| format!("cannot create {}: {e}", qemu_build.display()))?;
        // A failed `configure` leaves the build directory half written, so no earlier stamp may survive it.
        remove_if_present(&stamp)?;
        // Running `configure` again in place is safe: it discards Meson's state itself, and ninja rebuilds
        // only what the new options change.
        let mut cfg = Command::new(qemu_src.join("configure"));
        cfg.current_dir(&qemu_build).args(&args);
        run_tool(&mut cfg)?;
        write(&stamp, &wanted)?;
    }

    // ninja only relinks when libluigi.a is newer than the binary, and Cargo can put an older archive back in
    // place (it hard-links whichever one matches the current build). Compare with what was linked last instead.
    let bin = qemu_build.join("qemu-system-aarch64");
    let lib = lib_dir.join("libluigi.a");
    let meta = fs::metadata(&lib).map_err(|e| format!("cannot stat {}: {e}", lib.display()))?;
    let modified = meta
        .modified()
        .map_err(|e| format!("cannot stat {}: {e}", lib.display()))?;
    let linked = library_stamp(&lib, meta.len(), modified);
    let link_stamp = qemu_build.join(LINK_STAMP);
    if fs::read_to_string(&link_stamp).ok().as_deref() != Some(linked.as_str()) {
        remove_if_present(&bin)?;
    }

    let mut ninja = Command::new("ninja");
    // The VNC server does not start without the default keymap.
    ninja
        .arg("-C")
        .arg(&qemu_build)
        .args(["qemu-system-aarch64", "pc-bios/keymaps/en-us"]);
    run_tool(&mut ninja)?;
    write(&link_stamp, &linked)?;

    println!("QEMU binary: {}", bin.display());
    let _ = root;
    Ok(())
}

/// Arguments for QEMU's `configure`; `lib_dir` differs between the debug and release profiles.
fn configure_args(inc_dir: &Path, lib_dir: &Path) -> Vec<String> {
    let mut args = vec![
        "--target-list=aarch64-softmmu".to_owned(),
        "-Dluigi=enabled".to_owned(),
        format!("-Dluigi_include_dir={}", inc_dir.display()),
        format!("-Dluigi_lib_dir={}", lib_dir.display()),
    ];
    args.extend(
        [
            "--disable-docs",
            "--disable-gtk",
            "--disable-sdl",
            // virt-manager shows the guest display through VNC.
            "--enable-vnc",
            "--disable-spice",
            "--disable-brlapi",
            "--disable-curses",
            "--disable-opengl",
            "--disable-virglrenderer",
            "--disable-capstone",
            "--disable-user",
            "--disable-linux-user",
            "--disable-plugins",
        ]
        .map(str::to_owned),
    );
    args
}

fn stamp_text(args: &[String]) -> String {
    args.iter().map(|arg| format!("{arg}\n")).collect()
}

fn needs_configure(has_build_ninja: bool, stamp: Option<&str>, wanted: &str) -> bool {
    !has_build_ninja || stamp != Some(wanted)
}

/// Identifies the archive QEMU was linked with.
fn library_stamp(path: &Path, len: u64, modified: SystemTime) -> String {
    let since_epoch = modified.duration_since(UNIX_EPOCH).unwrap_or_default();
    format!("{}\n{len}\n{}\n", path.display(), since_epoch.as_nanos())
}

fn write(path: &Path, text: &str) -> Result {
    fs::write(path, text).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn remove_if_present(path: &Path) -> Result {
    match fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(format!("cannot remove {}: {e}", path.display())),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    fn stamp_for(lib_dir: &str) -> String {
        stamp_text(&configure_args(Path::new("/t/luigi/include"), Path::new(lib_dir)))
    }

    #[test]
    fn stamp_holds_one_argument_per_line() {
        let stamp = stamp_for("/t/release");
        assert!(stamp.starts_with("--target-list=aarch64-softmmu\n-Dluigi=enabled\n"));
        assert!(stamp.contains("\n-Dluigi_lib_dir=/t/release\n"));
        assert!(stamp.ends_with("\n--disable-plugins\n"));
    }

    #[test]
    fn configures_again_when_the_stamp_does_not_match() {
        let debug = stamp_for("/t/debug");
        let release = stamp_for("/t/release");
        assert!(!needs_configure(true, Some(&release), &release));
        assert!(needs_configure(true, Some(&debug), &release));
        assert!(needs_configure(true, None, &release));
        assert!(needs_configure(false, Some(&release), &release));
    }

    #[test]
    fn library_stamp_changes_with_an_older_or_resized_archive() {
        let path = Path::new("/t/release/libluigi.a");
        let time = UNIX_EPOCH + Duration::from_secs(100);
        let linked = library_stamp(path, 10, time);
        assert_eq!(linked, library_stamp(path, 10, time));
        assert_ne!(linked, library_stamp(path, 10, time - Duration::from_nanos(1)));
        assert_ne!(linked, library_stamp(path, 11, time));
    }
}
