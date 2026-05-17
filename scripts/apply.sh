#!/usr/bin/env bash
# Apply the tflite_wake_word component to a local xiaozhi-esp32 checkout.
#
# Usage:
#     scripts/apply.sh /path/to/xiaozhi-esp32
#     scripts/apply.sh                          # auto-detects if cwd is xiaozhi-esp32
#
# What it does:
#   1. Symlinks components/tflite_wake_word/ into <xiaozhi>/components/
#   2. Applies patches/xiaozhi-esp32.patch (audio_service.cc + Kconfig + CMakeLists)
#
# Rerunning is safe: existing symlink is left alone, and `git apply` is
# preceded by a `git apply --check` dry-run to skip if already applied.

set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPONENT_SRC="$THIS_DIR/components/tflite_wake_word"
PATCH="$THIS_DIR/patches/xiaozhi-esp32.patch"

XZ_ROOT="${1:-$PWD}"

if [[ ! -d "$XZ_ROOT/main/audio/wake_words" ]]; then
    echo "ERROR: $XZ_ROOT does not look like a xiaozhi-esp32 checkout." >&2
    echo "       expected main/audio/wake_words/ to exist." >&2
    exit 1
fi
XZ_ROOT="$(cd "$XZ_ROOT" && pwd)"

echo "==> xiaozhi-esp32 root: $XZ_ROOT"
echo "==> component source:   $COMPONENT_SRC"

# 1. Symlink component
TARGET="$XZ_ROOT/components/tflite_wake_word"
mkdir -p "$XZ_ROOT/components"
if [[ -L "$TARGET" ]]; then
    echo "==> component symlink already in place: $TARGET → $(readlink "$TARGET")"
elif [[ -e "$TARGET" ]]; then
    echo "ERROR: $TARGET already exists and is not a symlink. Refusing to overwrite." >&2
    exit 1
else
    ln -s "$COMPONENT_SRC" "$TARGET"
    echo "==> symlinked component → $TARGET"
fi

# 2. Apply patch (dry-run first)
cd "$XZ_ROOT"
if git apply --check "$PATCH" >/dev/null 2>&1; then
    git apply "$PATCH"
    echo "==> patch applied: $PATCH"
elif git apply --reverse --check "$PATCH" >/dev/null 2>&1; then
    echo "==> patch already applied (reverse check succeeded)"
else
    echo "ERROR: patch will not apply cleanly. Manual rebase needed." >&2
    echo "       Inspect: $PATCH" >&2
    exit 1
fi

cat <<EOF

==> SUCCESS

Next steps:
    cd $XZ_ROOT
    idf.py set-target esp32s3
    idf.py menuconfig
        → Component config → Wake Word Implementation Type
            → TFLite-Micro wake word (microWakeWord .tflite)
        → TFLite-Micro wake-word backend
            → set model name, label, probability cutoff, etc.
    # Drop your .tflite at:
    #   components/tflite_wake_word/models/<MODEL_NAME>.tflite
    idf.py build flash monitor

See components/tflite_wake_word/README.md for the full setup.
EOF
