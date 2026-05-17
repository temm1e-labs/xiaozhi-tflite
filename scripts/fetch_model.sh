#!/usr/bin/env bash
# Download a published microWakeWord .tflite from HuggingFace Hub and drop
# it into components/tflite_wake_word/models/ at the basename the Kconfig
# expects (CONFIG_TFLITE_WW_MODEL_NAME defaults to "greet_wakeword_v0").
#
# Usage:
#     scripts/fetch_model.sh                                            # defaults below
#     scripts/fetch_model.sh nagisanzeninz/tofu-wakeword-v0
#     scripts/fetch_model.sh nagisanzeninz/greet-wakeword-v0 greet_wakeword_v0
#
# Args:
#     $1  HF repo id     (default: nagisanzeninz/greet-wakeword-v0)
#     $2  output basename (default: derived from repo id; e.g. greet_wakeword_v0)
#
# Looks up the .tflite filename automatically via HfApi.list_repo_files so
# this works regardless of the publishing naming convention. Defaults
# match what the customWakeWord training pipeline publishes.

set -euo pipefail

REPO_ID="${1:-nagisanzeninz/greet-wakeword-v0}"

# Derive a default basename from the repo: greet-wakeword-v0 → greet_wakeword_v0
default_basename=$(basename "$REPO_ID" | tr '-' '_')
OUT_BASENAME="${2:-$default_basename}"

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="$THIS_DIR/components/tflite_wake_word/models"
OUT_PATH="$MODELS_DIR/${OUT_BASENAME}.tflite"

echo "==> repo:    $REPO_ID"
echo "==> output:  $OUT_PATH"

if ! command -v python3 >/dev/null 2>&1; then
    echo "ERROR: python3 not found" >&2
    exit 1
fi

if ! python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    echo "ERROR: huggingface_hub not installed. Run: pip install huggingface_hub" >&2
    exit 1
fi

mkdir -p "$MODELS_DIR"

# List repo files, pick the .tflite (there should be exactly one in a
# microWakeWord release; fail loudly otherwise).
python3 - <<PY
import sys
from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
files = api.list_repo_files("$REPO_ID")
tflites = [f for f in files if f.endswith(".tflite")]
if not tflites:
    print(f"ERROR: no .tflite in repo $REPO_ID. files={files}", file=sys.stderr)
    sys.exit(1)
if len(tflites) > 1:
    print(f"WARN: multiple .tflite in repo; using first. {tflites}", file=sys.stderr)

src = tflites[0]
print(f"  remote: {src}")
path = hf_hub_download("$REPO_ID", src, local_dir="$MODELS_DIR",
                       local_dir_use_symlinks=False)
import os, shutil
shutil.move(path, "$OUT_PATH")
size = os.path.getsize("$OUT_PATH")
print(f"  ✓ wrote $OUT_PATH ({size:,} bytes)")
PY

cat <<EOF

==> Next: set CONFIG_TFLITE_WW_MODEL_NAME to "$OUT_BASENAME" in menuconfig,
    or pass -DCONFIG_TFLITE_WW_MODEL_NAME=$OUT_BASENAME on the build command.
EOF
