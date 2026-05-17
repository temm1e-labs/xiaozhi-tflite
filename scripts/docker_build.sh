#!/usr/bin/env bash
# Compile-check the patched XiaoZhi firmware inside the official ESP-IDF
# Docker image. Useful as a CI smoke-test without installing the toolchain
# locally (~5 GB).
#
# Usage:
#     scripts/docker_build.sh                                 # uses ESP32-S3-BOX-3 default
#     scripts/docker_build.sh esp32s3                         # alternate target
#     scripts/docker_build.sh esp32p4
#
# What it does:
#     1. Clones xiaozhi-esp32 to /tmp/xz_docker_build/xiaozhi (if absent)
#     2. Symlinks our tflite_wake_word component into it
#     3. Applies patches/xiaozhi-esp32.patch
#     4. Runs `idf.py set-target $TARGET build` inside espressif/idf:release-v5.3
#
# Requires: docker. The first run pulls ~1.5 GB. Subsequent runs are fast
# because the IDF image caches the toolchain.

set -euo pipefail

TARGET="${1:-esp32s3}"
THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${TMPDIR:-/tmp}/xz_docker_build"
XZ_DIR="$WORK_DIR/xiaozhi"

echo "==> target:     $TARGET"
echo "==> workdir:    $WORK_DIR"
echo "==> component:  $THIS_DIR/components/tflite_wake_word"

mkdir -p "$WORK_DIR"
if [[ ! -d "$XZ_DIR/.git" ]]; then
    echo "==> cloning xiaozhi-esp32 (one-time, ~16 MB)"
    git clone --depth 1 https://github.com/78/xiaozhi-esp32.git "$XZ_DIR"
fi

# Symlink + apply patch via the standard apply.sh
"$THIS_DIR/scripts/apply.sh" "$XZ_DIR"

# Need a default .tflite in models/ or the build emits a warning. Use a
# 1-byte placeholder if no real model is present.
MODELS_DIR="$THIS_DIR/components/tflite_wake_word/models"
if ! ls "$MODELS_DIR"/*.tflite >/dev/null 2>&1; then
    echo "==> no model in $MODELS_DIR — creating placeholder for build test"
    printf "\x00" > "$MODELS_DIR/greet_wakeword_v0.tflite"
fi

cat <<EOF

==> Running idf.py inside docker. First run pulls the image (~1.5 GB), subsequent runs are fast.

EOF

docker run --rm \
    -v "$XZ_DIR":/project \
    -v "$THIS_DIR":/component_source:ro \
    -w /project \
    espressif/idf:release-v5.3 \
    bash -lc "
        set -e
        # Make sure our symlink resolves inside the container
        rm -f components/tflite_wake_word
        ln -s /component_source/components/tflite_wake_word components/tflite_wake_word
        idf.py set-target $TARGET
        idf.py reconfigure
        # Set CONFIG_USE_TFLITE_WAKE_WORD=y via sdkconfig
        echo 'CONFIG_USE_TFLITE_WAKE_WORD=y' >> sdkconfig.defaults
        echo '# CONFIG_USE_AFE_WAKE_WORD is not set' >> sdkconfig.defaults
        echo '# CONFIG_USE_CUSTOM_WAKE_WORD is not set' >> sdkconfig.defaults
        echo '# CONFIG_USE_ESP_WAKE_WORD is not set' >> sdkconfig.defaults
        echo '# CONFIG_WAKE_WORD_DISABLED is not set' >> sdkconfig.defaults
        idf.py reconfigure
        idf.py build
    "

echo "==> done. firmware at $XZ_DIR/build/xiaozhi.bin"
