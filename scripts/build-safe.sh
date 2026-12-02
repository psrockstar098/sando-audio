#!/usr/bin/env bash
# sando-audio safe build — mirrors .github/workflows/ci.yml for Ubuntu 24.04.
#
# Gets everything the program needs to build on a fresh Ubuntu 24.04
# machine (the owner's HP laptop, Ryzen 3, no GPU) and then builds it:
#   1. pre-flight checks (read-only — never modifies the system without
#      consent; a missing host tool exits with the apt command to run)
#   2. config/sando.toml created from the example only if absent
#   3. audio.cpp v0.9.5 cloned, built and vendored under
#      third-party/audiocpp/ (skipped when already present)
#   4. sando-audio built with zig 0.17.1
#   5. optional model download with --with-models (byte-count verified)
#   6. verification: config validate, doctor, full test suite
#
# Usage:
#   scripts/build-safe.sh [--with-models] [--rebuild-audiocpp]
#                         [--no-fetch-zig]
#
# A failed step never leaves a half-built third-party/audiocpp/ or
# models/: staging lives in .build-tmp/, removed by the EXIT trap.
# Zig is never overwritten: when the zig on PATH is missing or not
# 0.17.1, the official tarball is downloaded into repo-local
# .tools/zig-0.17.1/ and used from there (unless --no-fetch-zig).
set -euo pipefail

ZIG_VERSION="0.17.1"
AUDIOCPP_VERSION="0.9.5"
AUDIOCPP_REPO="https://github.com/0xShug0/audio.cpp"
MOONSHINE_URL="https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Moonshine-Streaming-GGUF/moonshine-streaming-small-q8_0.gguf"
MOONSHINE_BYTES="300622464"
QWEN_TTS_URL="https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Qwen3-TTS-12Hz-0.6B-Base-GGUF/qwen3-tts-12hz-0.6b-base-q8_0.gguf"
QWEN_TTS_BYTES="1991217728"

WITH_MODELS=0
REBUILD_AUDIOCPP=0
NO_FETCH_ZIG=0

for arg in "$@"; do
    case "$arg" in
        --with-models) WITH_MODELS=1 ;;
        --rebuild-audiocpp) REBUILD_AUDIOCPP=1 ;;
        --no-fetch-zig) NO_FETCH_ZIG=1 ;;
        -h|--help)
            echo "Usage: scripts/build-safe.sh [--with-models] [--rebuild-audiocpp] [--no-fetch-zig]"
            exit 0
            ;;
        *)
            echo "error: unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

# Always operate from the repo root, wherever the script is invoked from.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

BUILD_TMP="$REPO_ROOT/.build-tmp"
cleanup_tmp() {
    rm -rf "$BUILD_TMP"
}
trap cleanup_tmp EXIT

die() {
    echo "error: $*" >&2
    exit 1
}

# ---------------------------------------------------------------- pre-flight
echo "== pre-flight =="

if [ -f /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    if [ "${NAME:-}" != "Ubuntu" ] || [ "${VERSION_ID:-}" != "24.04" ]; then
        echo "warning: this script mirrors CI for Ubuntu 24.04; detected ${NAME:-unknown} ${VERSION_ID:-unknown} — continuing anyway" >&2
    fi
fi

# Disk: audio.cpp build + sando-audio need 2 GB; models need 4.5 GB total.
NEED_MB=2000
if [ "$WITH_MODELS" -eq 1 ]; then NEED_MB=4500; fi
FREE_MB="$(df -Pm . | awk 'NR==2 {print $4}')"
if [ "$FREE_MB" -lt "$NEED_MB" ]; then
    die "need at least ${NEED_MB} MB free disk (have ${FREE_MB} MB)"
fi
echo "disk OK (${FREE_MB} MB free, need ${NEED_MB} MB)"

for tool in git curl cmake g++ make; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        die "missing host tool: $tool — run: sudo apt update && sudo apt install -y build-essential cmake git curl"
    fi
done
echo "host tools OK (git curl cmake g++ make)"

# Live mic/speaker (ALSA) is optional: the build works without it, but
# the device backend only compiles when the headers are present.
if [ -f /usr/include/alsa/asoundlib.h ]; then
    echo "ALSA headers OK (live mic/speaker backend will build)"
else
    echo "warning: /usr/include/alsa/asoundlib.h not found — live mic/speaker will build as null-device-only; for live audio run: sudo apt install -y libasound2-dev" >&2
fi

# Parallelism: one job when the machine is short on RAM, else all cores.
MEM_KB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
if [ "$MEM_KB" -lt 2097152 ]; then
    JOBS=1
else
    JOBS="$(nproc)"
fi
echo "build jobs: -j$JOBS (MemAvailable ${MEM_KB} KiB)"

# ------------------------------------------------------------- zig 0.17.1
ZIG_BIN=""
if command -v zig >/dev/null 2>&1; then
    if [ "$(zig version)" = "$ZIG_VERSION" ]; then
        ZIG_BIN="$(command -v zig)"
        echo "zig OK ($ZIG_VERSION at $ZIG_BIN)"
    else
        echo "warning: zig on PATH is $(zig version), need $ZIG_VERSION — not overwriting it" >&2
    fi
fi

if [ -z "$ZIG_BIN" ]; then
    LOCAL_ZIG="$REPO_ROOT/.tools/zig-$ZIG_VERSION/zig"
    if [ -x "$LOCAL_ZIG" ] && [ "$("$LOCAL_ZIG" version)" = "$ZIG_VERSION" ]; then
        ZIG_BIN="$LOCAL_ZIG"
        echo "zig OK ($ZIG_VERSION at $ZIG_BIN)"
    elif [ "$NO_FETCH_ZIG" -eq 1 ]; then
        die "zig $ZIG_VERSION not on PATH (found $(command -v zig || echo none)) — download it from https://ziglang.org/download/$ZIG_VERSION/ and put it on PATH, or re-run without --no-fetch-zig"
    else
        ARCH="$(uname -m)"
        case "$ARCH" in
            x86_64) ZIG_TARBALL="zig-x86_64-linux-$ZIG_VERSION.tar.xz" ;;
            aarch64) ZIG_TARBALL="zig-aarch64-linux-$ZIG_VERSION.tar.xz" ;;
            *) die "unsupported architecture for the Zig download: $ARCH" ;;
        esac
        echo "downloading Zig $ZIG_VERSION into .tools/ (repo-local, your system zig is untouched)..."
        mkdir -p "$REPO_ROOT/.tools"
        TMP_ZIG="$BUILD_TMP/zig.tar.xz"
        mkdir -p "$BUILD_TMP"
        curl -fSL --max-time 900 -o "$TMP_ZIG" "https://ziglang.org/download/$ZIG_VERSION/$ZIG_TARBALL"
        tar -xJf "$TMP_ZIG" -C "$REPO_ROOT/.tools"
        # The tarball extracts as zig-<arch>-linux-<version>/; normalize
        # to .tools/zig-<version>/ so later runs find it by version.
        mv "$REPO_ROOT/.tools/${ZIG_TARBALL%.tar.xz}" "$REPO_ROOT/.tools/zig-$ZIG_VERSION"
        ZIG_BIN="$LOCAL_ZIG"
        [ -x "$ZIG_BIN" ] || die "downloaded Zig tarball did not contain $ZIG_BIN"
        echo "zig OK ($ZIG_VERSION at $ZIG_BIN)"
    fi
fi

# ------------------------------------------------------------------- config
echo "== config =="
if [ -f config/sando.toml ]; then
    echo "config/sando.toml exists — leaving it untouched"
else
    cp config/sando.example.toml config/sando.toml
    echo "created config/sando.toml from config/sando.example.toml"
fi

# ------------------------------------------------------- audio.cpp v0.9.5
echo "== audio.cpp $AUDIOCPP_VERSION =="
AUDIOCPP_OK=0
if [ "$REBUILD_AUDIOCPP" -eq 0 ] && [ -f third-party/audiocpp/include/audiocpp.h ] && [ -f third-party/audiocpp/lib/libaudiocpp.so ]; then
    AUDIOCPP_OK=1
    echo "third-party/audiocpp/ already present — skipping clone/build (use --rebuild-audiocpp to force)"
fi

if [ "$AUDIOCPP_OK" -eq 0 ]; then
    mkdir -p "$BUILD_TMP"
    echo "cloning $AUDIOCPP_REPO (tag v$AUDIOCPP_VERSION)..."
    git clone --depth 1 --branch "v$AUDIOCPP_VERSION" "$AUDIOCPP_REPO" "$BUILD_TMP/audio.cpp"
    echo "configuring CMake (same flags as CI)..."
    cmake -S "$BUILD_TMP/audio.cpp" -B "$BUILD_TMP/audio.cpp/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS=-g0 \
        -DAUDIOCPP_BUILD_C_API=ON \
        -DAUDIOCPP_VERSION="$AUDIOCPP_VERSION" \
        -DENGINE_ENABLE_CPU_ALL_VARIANTS=ON \
        -DENGINE_ENABLE_CUDA=OFF \
        -DENGINE_ENABLE_HIP=OFF \
        -DENGINE_ENABLE_VULKAN=OFF \
        -DENGINE_ENABLE_WEBGPU=OFF \
        -DENGINE_ENABLE_SYCL=OFF \
        -DENGINE_ENABLE_METAL=OFF \
        -DENGINE_ENABLE_LLAMAFILE=OFF
    echo "building --target audiocpp (-j$JOBS)..."
    cmake --build "$BUILD_TMP/audio.cpp/build" --target audiocpp -j"$JOBS"
    echo "staging vendored files..."
    mkdir -p "$BUILD_TMP/audiocpp-staging/lib" "$BUILD_TMP/audiocpp-staging/include"
    cp -a "$BUILD_TMP/audio.cpp/build/bin/"*.so* "$BUILD_TMP/audiocpp-staging/lib/"
    cp -a "$BUILD_TMP/audio.cpp/include/." "$BUILD_TMP/audiocpp-staging/include/"
    [ -f "$BUILD_TMP/audiocpp-staging/lib/libaudiocpp.so" ] || die "staged libaudiocpp.so missing after build"
    [ -f "$BUILD_TMP/audiocpp-staging/include/audiocpp.h" ] || die "staged audiocpp.h missing after build"
    rm -rf third-party/audiocpp
    mkdir -p third-party
    mv "$BUILD_TMP/audiocpp-staging" third-party/audiocpp
    rm -rf "$BUILD_TMP/audio.cpp" # reclaim the ~715 MB source tree
    echo "audio.cpp $AUDIOCPP_VERSION vendored under third-party/audiocpp/"
fi

# ------------------------------------------------------------ build engine
echo "== build sando-audio =="
"$ZIG_BIN" build -j"$JOBS" -Dcpu=baseline
echo "build OK: ./zig-out/bin/sando-audio"

# ------------------------------------------------------- optional models
if [ "$WITH_MODELS" -eq 1 ]; then
    echo "== models =="
    mkdir -p models
    download_model() {
        local url="$1" dest="$2" bytes="$3"
        if [ -f "$dest" ] && [ "$(stat -c%s "$dest")" = "$bytes" ]; then
            echo "$dest already present (${bytes} bytes) — skipping"
            return 0
        fi
        echo "downloading $dest..."
        curl -fSL -o "$dest.part" "$url"
        [ "$(stat -c%s "$dest.part")" = "$bytes" ] || die "$dest.part has the wrong size (expected $bytes bytes)"
        mv "$dest.part" "$dest"
        echo "$dest OK (${bytes} bytes)"
    }
    download_model "$MOONSHINE_URL" models/moonshine-streaming-small-q8_0.gguf "$MOONSHINE_BYTES"
    download_model "$QWEN_TTS_URL" models/qwen3-tts-12hz-0.6b-base-q8_0.gguf "$QWEN_TTS_BYTES"
fi

# -------------------------------------------------------------- verify
echo "== verify =="
./zig-out/bin/sando-audio config validate config/sando.toml
echo "config validate OK"
DOCTOR_OUT="$(./zig-out/bin/sando-audio doctor)"
echo "$DOCTOR_OUT"
echo "$DOCTOR_OUT" | grep -F "audio.cpp: linked (abi 0x300, build 0.9.5" >/dev/null \
    || die "doctor did not report audio.cpp 0.9.5 linked"
echo "doctor OK (audio.cpp 0.9.5 linked)"
"$ZIG_BIN" build test -Dcpu=baseline
TESTBIN="$(ls -td .zig-cache/o/*/test | head -1)"
[ -x "$TESTBIN" ] || die "no test binary found under .zig-cache/o/"
"$TESTBIN"

echo
echo "safe build complete."
