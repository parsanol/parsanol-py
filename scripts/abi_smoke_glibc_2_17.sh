#!/usr/bin/env bash
# Prove a manylinux2014 armv7 engine actually runs on glibc 2.17.
#
# The manylinux2014_armv7l wheel is cross-built in the rust-cross image
# (x86_64 host, armv7 glibc 2.17 sysroot), so no armv7 glibc 2.17
# container with a Python new enough for this package exists to replay
# the suite there. This script supplies the missing runtime proof:
#
#   prepare  (inside the rust-cross manylinux2014-cross container)
#     - compiles a tiny C harness against the vendored libparsanol.so
#       with the image's armv7 cross gcc and its glibc 2.17 sysroot
#     - asserts the .so asks for no glibc symbol newer than 2.17
#     - stages the sysroot, the .so, and the harness under tmp/
#   run      (on the ubuntu runner, after installing qemu-user-static)
#     - executes the harness with qemu-arm under that glibc 2.17
#       sysroot, driving the wheel's own libparsanol.so through the C
#       ABI (version, parse, free)
#
# The full Python suite then replays on armv7 glibc in the
# manylinux_2_31 container (see wheels.yml); this harness is the
# glibc-2.17 leg of the same honesty requirement.
set -euo pipefail

MODE="${1:?usage: abi_smoke_glibc_2_17.sh prepare|run}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TRIPLE="${PARSANOL_CROSS_TRIPLE:-armv7-unknown-linux-gnueabihf}"
STAGE="$ROOT/tmp/glibc-2.17-proof"
SO="$ROOT/src/parsanol/lib/libparsanol.so"

case "$MODE" in
  prepare)
    sysroot="/usr/$TRIPLE/$TRIPLE/sysroot"
    [ -d "$sysroot" ] || { echo "missing cross sysroot: $sysroot" >&2; exit 1; }
    mkdir -p "$STAGE/sysroot"
    cp -a "$sysroot/." "$STAGE/sysroot/"
    cp "$SO" "$STAGE/sysroot/lib/"

    # libgcc_s.so.1 is a NEEDED of the cdylib; the crosstool sysroot
    # does not always carry it, the cross gcc's own lib dir does.
    if [ ! -e "$STAGE/sysroot/lib/libgcc_s.so.1" ]; then
      libgcc_so="$(dirname "$("$TRIPLE-gcc" -print-libgcc-file-name)")/libgcc_s.so.1"
      cp "$libgcc_so" "$STAGE/sysroot/lib/"
    fi

    cat > "$STAGE/abi_smoke.c" <<'EOF'
/* Minimal C ABI smoke: the wheel's libparsanol.so must load and parse
   on glibc 2.17 (the manylinux_2_17 promise). */
#include <stdio.h>

extern const char *parsanol_version(void);
extern const char *parsanol_parg_parse(const char *grammar, const char *input);
extern void parsanol_parg_free(void *pointer);

int main(void) {
    const char *tree = parsanol_parg_parse(
        "{\"root\": 0, \"atoms\": [{\"Str\": {\"pattern\": \"ab\"}}]}", "ab");
    if (tree == 0) {
        fprintf(stderr, "FAIL: parsanol_parg_parse returned NULL\n");
        return 1;
    }
    printf("parsanol %s parsed on glibc 2.17: %s\n", parsanol_version(), tree);
    parsanol_parg_free((void *)tree);
    return 0;
}
EOF
    "$TRIPLE-gcc" "$STAGE/abi_smoke.c" "$SO" -o "$STAGE/abi_smoke"
    readelf_bin="$(command -v "${TRIPLE}-readelf" || command -v readelf)"
    PARSANOL_READELF="$readelf_bin" bash "$ROOT/scripts/assert_glibc_2_17.sh" "$SO"
    echo "staged glibc 2.17 ABI proof in $STAGE"
    ;;

  run)
    qemu-arm-static -L "$STAGE/sysroot" "$STAGE/abi_smoke"
    ;;

  *)
    echo "unknown mode: $MODE" >&2
    exit 1
    ;;
esac
