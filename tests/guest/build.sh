#!/bin/sh
# Parallel arm64 Linux kernel build inside the Alpine guest (M7).
set -e

case "${1-}" in
setup)
    apk add --no-cache build-base bison flex perl linux-headers bc elfutils-dev openssl-dev \
        diffutils findutils xz bash >/dev/null
    mkdir -p /tmp/linux
    xz -dc /tmp/guest/linux-*.tar.xz | tar x -C /tmp/linux
    cd "$(ls -d /tmp/linux/linux-* | head -n 1)"
    make ARCH=arm64 tinyconfig
    ;;
build)
    jobs="${2-1}"
    cd "$(ls -d /tmp/linux/linux-* | head -n 1)"
    make ARCH=arm64 -j"$jobs" Image
    test -f arch/arm64/boot/Image || {
        echo "missing arch/arm64/boot/Image" >&2
        exit 1
    }
    ;;
dmesg)
    command -v dmesg >/dev/null || {
        echo "dmesg not found" >&2
        exit 2
    }
    dmesg | grep -iE 'BUG|Oops|rcu.*stall|soft lockup|WARNING'
    ;;
*)
    echo "usage: build.sh <setup|build JOBS|dmesg>" >&2
    exit 2
    ;;
esac
