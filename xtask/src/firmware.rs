//! EDK2 pflash images for UEFI boots: unpack from `qemu-src`, extend to 64 MiB, fresh variable store.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::{Result, create_parent, run_tool};

const FLASH_SIZE: u64 = 64 << 20;
const CODE_NAME: &str = "edk2-aarch64-code.fd";
const VARS_NAME: &str = "edk2-arm-vars.fd";

/// Paths of the two pflash images to attach to `-M virt`.
pub(crate) struct Firmware {
    pub code: PathBuf,
    pub vars: PathBuf,
}

/// Unpacks the EDK2 code and variable-store images into `<target>/firmware` once and copies a fresh variable
/// store to `vars` if it does not exist yet.
pub(crate) fn prepare(target: &Path, vars: &Path) -> Result<Firmware> {
    let dir = target.join("firmware");
    let code = dir.join(CODE_NAME);
    let fresh_vars = dir.join(VARS_NAME);
    unpack(&target.join("qemu-src").join("pc-bios"), CODE_NAME, &code)?;
    unpack(&target.join("qemu-src").join("pc-bios"), VARS_NAME, &fresh_vars)?;
    ensure_flash_size(&code)?;
    ensure_flash_size(&fresh_vars)?;
    if !vars.exists() {
        create_parent(vars)?;
        let tmp = vars.with_file_name(format!(
            ".{}.{}.tmp",
            vars.file_name().and_then(|n| n.to_str()).unwrap_or("vars.fd"),
            std::process::id()
        ));
        std::fs::copy(&fresh_vars, &tmp)
            .map_err(|e| format!("cannot copy {} to {}: {e}", fresh_vars.display(), tmp.display()))?;
        std::fs::rename(&tmp, vars)
            .map_err(|e| format!("cannot rename {} to {}: {e}", tmp.display(), vars.display()))?;
    }
    ensure_flash_size(vars)?;
    Ok(Firmware {
        code,
        vars: vars.to_path_buf(),
    })
}

/// Decompresses `<dir>/<name>.bz2` to `<dest>` unless `<dest>` is already there.
fn unpack(dir: &Path, name: &str, dest: &Path) -> Result {
    if dest.is_file() {
        return Ok(());
    }
    let src = dir.join(format!("{name}.bz2"));
    if !src.is_file() {
        return Err(format!(
            "missing {}; extract QEMU into target/qemu-src first",
            src.display()
        ));
    }
    create_parent(dest)?;
    let tmp = dest.with_file_name(format!(
        ".{}.{}.tmp",
        dest.file_name().and_then(|n| n.to_str()).unwrap_or("firmware.fd"),
        std::process::id()
    ));
    let out = File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    let mut cmd = Command::new("bunzip2");
    cmd.arg("-c").arg(&src).stdout(Stdio::from(out));
    if let Err(e) = run_tool(&mut cmd) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, dest).map_err(|e| format!("cannot rename {} to {}: {e}", tmp.display(), dest.display()))
}

/// Both pflash drives must be 64 MiB; extend an image that is smaller.
fn ensure_flash_size(path: &Path) -> Result {
    let len = std::fs::metadata(path)
        .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
        .len();
    if len == FLASH_SIZE {
        return Ok(());
    }
    if len > FLASH_SIZE {
        return Err(format!(
            "{} is {len} bytes, expected at most {FLASH_SIZE} (64 MiB)",
            path.display()
        ));
    }
    let file = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    file.set_len(FLASH_SIZE)
        .map_err(|e| format!("cannot extend {} to 64 MiB: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extends_small_flash_image_and_keeps_large_one_an_error() {
        let dir = std::env::temp_dir().join(format!("luigi-firmware-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("vars.fd");
        std::fs::write(&path, [1u8; 16]).unwrap();
        ensure_flash_size(&path).unwrap();
        let len = std::fs::metadata(&path).unwrap().len();
        assert_eq!(len, FLASH_SIZE);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..16], &[1u8; 16]);
        assert!(ensure_flash_size(&path).is_ok());
        let big = dir.join("big.fd");
        std::fs::write(&big, []).unwrap();
        let f = OpenOptions::new().write(true).open(&big).unwrap();
        f.set_len(FLASH_SIZE + 4096).unwrap();
        assert!(ensure_flash_size(&big).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
