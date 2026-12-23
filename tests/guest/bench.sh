#!/bin/sh
# Benchmarks run inside the Alpine guest. The host types only this script's path and one subcommand.
set -e

BENCH=/tmp/bench

case "${1-}" in
setup)
    apk add --no-cache gcc musl-dev sqlite xz zstd >/dev/null
    mkdir -p "$BENCH"
    cd /tmp/guest/coremark
    gcc -O2 -I. -Iposix -DPERFORMANCE_RUN=1 -DFLAGS_STR='"-O2"' \
        core_list_join.c core_main.c core_matrix.c core_state.c core_util.c \
        posix/core_portme.c -o "$BENCH/coremark"
    # A 32 MiB sample of a tar of /usr, used by the compression and hash workloads.
    (cd / && tar -cf - usr) 2>/dev/null | head -c 33554432 > "$BENCH/usr.tar"
    size=$(wc -c < "$BENCH/usr.tar")
    [ "$size" -eq 33554432 ] || {
        echo "usr.tar is $size bytes, expected 33554432" >&2
        exit 1
    }
    gzip -6 -c "$BENCH/usr.tar" > "$BENCH/usr.tar.gz"
    ;;
coremark)
    "$BENCH/coremark" 0x0 0x0 0x66 10000
    ;;
sqlite3)
    sqlite3 :memory: < /tmp/guest/tests/guest/bench.sql
    ;;
gzip)
    gzip -6 -c "$BENCH/usr.tar" > /dev/null
    ;;
gunzip)
    gunzip -c "$BENCH/usr.tar.gz" > /dev/null
    ;;
xz)
    xz -1 -c "$BENCH/usr.tar" > /dev/null
    ;;
zstd)
    zstd -q -3 -c "$BENCH/usr.tar" > /dev/null
    ;;
sha256sum)
    sha256sum "$BENCH/usr.tar"
    ;;
awk)
    awk 'BEGIN {
        s = 0
        for (i = 1; i <= 200000; i++)
            s += 1.0 / (i + 1)
        printf "%.6f\n", s
    }'
    ;;
forkexec)
    i=0
    while [ "$i" -lt 1000 ]; do
        /bin/true
        i=$((i + 1))
    done
    ;;
shellloop)
    i=0
    while [ "$i" -lt 100000 ]; do
        i=$((i + 1))
    done
    ;;
*)
    echo "usage: bench.sh <setup|coremark|sqlite3|gzip|gunzip|xz|zstd|sha256sum|awk|forkexec|shellloop>" >&2
    exit 2
    ;;
esac
