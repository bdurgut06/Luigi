//! `cargo xtask qemu [--release]`: build `qemu-system-aarch64` with `accel/luigi`.

use std::fs;
use std::path::Path;
use std::process::Command;

use crate::{Profile, Result, build, run_tool};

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

    if !qemu_build.join("build.ninja").is_file() {
        fs::create_dir_all(&qemu_build).map_err(|e| format!("cannot create {}: {e}", qemu_build.display()))?;
        let mut cfg = Command::new(qemu_src.join("configure"));
        cfg.current_dir(&qemu_build)
            .arg("--target-list=aarch64-softmmu")
            .arg("-Dluigi=enabled")
            .arg(format!("-Dluigi_include_dir={}", inc_dir.display()))
            .arg(format!("-Dluigi_lib_dir={}", lib_dir.display()))
            .args([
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
            ]);
        run_tool(&mut cfg)?;
    }

    let mut ninja = Command::new("ninja");
    // The VNC server does not start without the default keymap.
    ninja
        .arg("-C")
        .arg(&qemu_build)
        .args(["qemu-system-aarch64", "pc-bios/keymaps/en-us"]);
    run_tool(&mut ninja)?;

    let bin = qemu_build.join("qemu-system-aarch64");
    println!("QEMU binary: {}", bin.display());
    let _ = root;
    Ok(())
}
