#!/usr/bin/env bash
# Vendor the engine into the wheel build (the cibuildwheel BEFORE_ALL).
#
# Runs INSIDE each wheel build environment — native runners, and the
# pinned manylinux/musllinux containers for the Linux legs. In a
# container the emulated/container userland IS the target: rustup (or,
# where rustup has no host triple, Alpine's packaged rust) installs in
# place and cargo builds natively for it. Cross builds pass
# PARSANOL_RUST_TARGET for the rust-cross containers (the image's env
# carries the target linker and glibc 2.17 sysroot). macOS builds both
# slices and lipos a universal2 engine; Windows legs pass
# PARSANOL_RUST_TARGET for the cross arches (the runner stays x64).
#
# The ENGINE SOURCE comes from the pinned release tree
# (parsanol-rs-version.txt carries the release COMMIT; the engine
# ships without tags), fetched here: cibuildwheel copies only the
# package directory into its build containers, and a submodule's
# content does not ride along — the leptris-py codeload pattern, with
# the commit bumped by every ride PR.
set -eu
cd "$(dirname "$0")/.."

echo "vendor_engine: uname -m=$(uname -m)"
if ! command -v cargo >/dev/null 2>&1; then
  case "$(uname -m)" in
    armv7l | armv8l)
      # the armv7-musl rust std cannot produce cdylibs at all ("does
      # not support these crate types" - and the rustup install script
      # 404s on the triple anyway). Alpine's own rust package ships a
      # dylib-capable rustc for armv7; edge carries one new enough for
      # the engine's MSRV. No rustup anywhere in this container.
      apk add -q rust cargo \
        --repository http://dl-cdn.alpinelinux.org/alpine/edge/main \
        --allow-untrusted
      ;;
    i686)
      # rustup ships no i686-unknown-linux-musl host at all (the
      # rustup-init download 404s), so the musl 32-bit containers take
      # Alpine's packaged rustc (host triple i586-alpine-linux-musl,
      # dynamic_linking=true) exactly like armv7. The glibc 32-bit
      # manylinux2014 container keeps the rustup host below.
      if [ "${PARSANOL_MUSL:-}" = "1" ]; then
        apk add -q rust cargo \
          --repository http://dl-cdn.alpinelinux.org/alpine/edge/main \
          --allow-untrusted
      else
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
      fi
      ;;
    *)
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
      ;;
  esac
  export PATH="$HOME/.cargo/bin:/usr/bin:$PATH"
fi

commit="$(cat parsanol-rs-version.txt)"
mkdir -p tmp/engine
curl -sL "https://codeload.github.com/parsanol/parsanol-rs/tar.gz/${commit}" \
  | tar xz --strip-components=1 -C tmp/engine

mkdir -p src/parsanol/lib

build() {
  extra="${1:-}"
  (cd tmp/engine && cargo build -p parsanol-ffi --release $extra)
}

# The cross link: the container supplies the foreign C toolchain and
# sysroot (the rust-cross manylinux2014-cross images set the target
# linker env), so a plain `cargo build --target` is the cross build.
build_cross() {
  target="${1:?cross mode needs PARSANOL_RUST_TARGET}"
  (cd tmp/engine && env -u CARGO_BUILD_TARGET \
    cargo build -p parsanol-ffi --release --target "$target")
}

os="$(uname -s)"
case "$os" in
  Linux)
    lib="libparsanol.so"
    out="tmp/engine/target/release/libparsanol.so"
    if [ -n "${PARSANOL_RUST_TARGET:-}" ]; then
      rustup target add "$PARSANOL_RUST_TARGET"
      build_cross "$PARSANOL_RUST_TARGET"
      out="tmp/engine/target/$PARSANOL_RUST_TARGET/release/libparsanol.so"
    else
    case "$(uname -m)" in
      x86_64 | aarch64)
        # the container is the target: a plain host build. rustup's
        # x86_64/aarch64 musl host targets default to a static CRT,
        # which refuses cdylib; in the musllinux containers disable
        # crt-static so the engine links dynamically against musl's
        # libc (maturin's musl dylib rule).
        host="$(rustc -vV | sed -n 's/^host: //p')"
        case "$host" in
          *musl*)
            (cd tmp/engine && RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C target-feature=-crt-static" \
              cargo build -p parsanol-ffi --release)
            ;;
          *)
            build
            ;;
        esac
        ;;
      i686)
        if [ "${PARSANOL_MUSL:-}" = "1" ]; then
          # Alpine's packaged rustc: a plain host build links the
          # container's musl gcc (dynamic_linking=true)
          build
        else
          rustup target add i686-unknown-linux-gnu
          build "--target i686-unknown-linux-gnu"
          out="tmp/engine/target/i686-unknown-linux-gnu/release/libparsanol.so"
        fi
        ;;
      armv7l | armv8l)
        # Alpine's packaged rustc uses host triple armv7-alpine-linux-musleabihf
        # (dynamic_linking=true). Forcing --target armv7-unknown-linux-musleabihf
        # selects upstream's static-only target spec and rejects cdylib.
        rustc -vV
        build
        ;;
      ppc64le)
        rustup target add powerpc64le-unknown-linux-gnu
        build "--target powerpc64le-unknown-linux-gnu"
        out="tmp/engine/target/powerpc64le-unknown-linux-gnu/release/libparsanol.so"
        ;;
      s390x)
        rustup target add s390x-unknown-linux-gnu
        build "--target s390x-unknown-linux-gnu"
        out="tmp/engine/target/s390x-unknown-linux-gnu/release/libparsanol.so"
        ;;
      riscv64)
        # the riscv64 tier ships musl-only today (the glibc images left
        # quay entirely) - PARSANOL_MUSL=1 selects the musl triple
        if [ "${PARSANOL_MUSL:-}" = "1" ]; then
          rustup target add riscv64gc-unknown-linux-musl
          build "--target riscv64gc-unknown-linux-musl"
          out="tmp/engine/target/riscv64gc-unknown-linux-musl/release/libparsanol.so"
        else
          rustup target add riscv64gc-unknown-linux-gnu
          build "--target riscv64gc-unknown-linux-gnu"
          out="tmp/engine/target/riscv64gc-unknown-linux-gnu/release/libparsanol.so"
        fi
        ;;
      *)
        echo "unsupported linux arch $(uname -m)" >&2
        exit 1
        ;;
    esac
    fi
    cp "$out" "src/parsanol/lib/$lib"
    ;;

  Darwin)
    # universal2: both slices built, lipo'd into one engine
    rustup target add x86_64-apple-darwin aarch64-apple-darwin
    build "--target x86_64-apple-darwin"
    build "--target aarch64-apple-darwin"
    lipo -create \
      tmp/engine/target/x86_64-apple-darwin/release/libparsanol.dylib \
      tmp/engine/target/aarch64-apple-darwin/release/libparsanol.dylib \
      -output src/parsanol/lib/libparsanol.dylib
    ;;

  MINGW* | MSYS* | CYGWIN*)
    target="${PARSANOL_RUST_TARGET:-}"
    if [ -n "$target" ]; then
      rustup target add "$target"
      build "--target $target"
      out="tmp/engine/target/$target/release/parsanol.dll"
    else
      build
      out="tmp/engine/target/release/parsanol.dll"
    fi
    cp "$out" "src/parsanol/lib/parsanol.dll"
    ;;

  *)
    echo "unsupported OS $os" >&2
    exit 1
    ;;
esac

# -- the compiled Python binding (parsanol-py#177) ----------------------
# The PyO3 extension (abi3-py39) links the same fetched engine tree's
# rlib. One extension per platform serves every CPython >= 3.9:
#   Linux / macOS   src/parsanol/_native.abi3.so
#   Windows         src/parsanol/_native.pyd
# A free-threaded interpreter is a different ABI (PyO3 ignores the abi3
# feature there and builds a version-specific module that declares
# Py_MOD_GIL_NOT_USED, parsanol-py#183): stage it under the interpreter's
# own EXT_SUFFIX (e.g. `_native.cpython-314t-darwin.so`) so the importer
# finds it.
# The pure-Python ctypes binding in _ffi.py stays the fallback for an
# install without the extension (sdist) or an engine of another version.
export PYO3_PYTHON="${PYO3_PYTHON:-$(command -v python3)}"
python_free_threaded() {
  "$PYO3_PYTHON" -c 'import sysconfig; print(int(sysconfig.get_config_var("Py_GIL_DISABLED") or 0))' 2>/dev/null || echo 0
}
if [ "$(python_free_threaded)" = "1" ]; then
  native_stage="src/parsanol/_native$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
else
  case "$os" in
    MINGW* | MSYS* | CYGWIN*) native_stage="src/parsanol/_native.pyd" ;;
    *) native_stage="src/parsanol/_native.abi3.so" ;;
  esac
fi
native_manifest="ext/parsanol_native/Cargo.toml"
native_build() {
  cargo build --manifest-path "$native_manifest" --release "$@"
}

case "$os" in
  Linux)
    if [ -n "${PARSANOL_RUST_TARGET:-}" ]; then
      target="$PARSANOL_RUST_TARGET"
      env -u CARGO_BUILD_TARGET cargo build --manifest-path "$native_manifest" \
        --release --target "$target"
      native_out="ext/parsanol_native/target/$target/release/libparsanol_native.so"
    else
      case "$(uname -m)" in
        x86_64 | aarch64)
          host="$(rustc -vV | sed -n 's/^host: //p')"
          case "$host" in
            *musl*)
              RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C target-feature=-crt-static" \
                native_build
              ;;
            *)
              native_build
              ;;
          esac
          native_out="ext/parsanol_native/target/release/libparsanol_native.so"
          ;;
        i686)
          if [ "${PARSANOL_MUSL:-}" = "1" ]; then
            native_build
            native_out="ext/parsanol_native/target/release/libparsanol_native.so"
          else
            native_build --target i686-unknown-linux-gnu
            native_out="ext/parsanol_native/target/i686-unknown-linux-gnu/release/libparsanol_native.so"
          fi
          ;;
        armv7l | armv8l)
          native_build
          native_out="ext/parsanol_native/target/release/libparsanol_native.so"
          ;;
        ppc64le)
          native_build --target powerpc64le-unknown-linux-gnu
          native_out="ext/parsanol_native/target/powerpc64le-unknown-linux-gnu/release/libparsanol_native.so"
          ;;
        s390x)
          native_build --target s390x-unknown-linux-gnu
          native_out="ext/parsanol_native/target/s390x-unknown-linux-gnu/release/libparsanol_native.so"
          ;;
        riscv64)
          if [ "${PARSANOL_MUSL:-}" = "1" ]; then
            native_build --target riscv64gc-unknown-linux-musl
            native_out="ext/parsanol_native/target/riscv64gc-unknown-linux-musl/release/libparsanol_native.so"
          else
            native_build --target riscv64gc-unknown-linux-gnu
            native_out="ext/parsanol_native/target/riscv64gc-unknown-linux-gnu/release/libparsanol_native.so"
          fi
          ;;
        *)
          echo "unsupported linux arch $(uname -m) for the native extension" >&2
          exit 1
          ;;
      esac
    fi
    [ -f "$native_out" ] || { echo "native extension build missing: $native_out" >&2; exit 1; }
    cp "$native_out" "$native_stage"
    ;;

  Darwin)
    rustup target add x86_64-apple-darwin aarch64-apple-darwin
    native_build --target x86_64-apple-darwin
    native_build --target aarch64-apple-darwin
    lipo -create \
      ext/parsanol_native/target/x86_64-apple-darwin/release/libparsanol_native.dylib \
      ext/parsanol_native/target/aarch64-apple-darwin/release/libparsanol_native.dylib \
      -output "$native_stage"
    ;;

  MINGW* | MSYS* | CYGWIN*)
    target="${PARSANOL_RUST_TARGET:-}"
    if [ -n "$target" ]; then
      native_build --target "$target"
      native_out="ext/parsanol_native/target/$target/release/parsanol_native.dll"
    else
      native_build
      native_out="ext/parsanol_native/target/release/parsanol_native.dll"
    fi
    [ -f "$native_out" ] || { echo "native extension build missing: $native_out" >&2; exit 1; }
    cp "$native_out" "$native_stage"
    ;;

  *)
    echo "unsupported OS $os for the native extension" >&2
    exit 1
    ;;
esac

echo "vendored from parsanol-rs @${commit:0,12}: $(ls src/parsanol/lib) + $native_stage"
