#!/usr/bin/env bash
# Download LLaVA model weights from HuggingFace Hub.
# Usage: bash scripts/download_model.sh [MODEL_ID]
set -euo pipefail

MODEL_ID="${1:-liuhaotian/llava-v1.5-7b}"
DEST="./checkpoints/$(basename "$MODEL_ID")"

echo "Downloading $MODEL_ID to $DEST"

pip install -q huggingface_hub

python - <<PYEOF
from huggingface_hub import snapshot_download
import sys
snapshot_download(
    repo_id="$MODEL_ID",
    local_dir="$DEST",
    ignore_patterns=["*.msgpack", "flax_model*", "tf_model*"],
)
print(f"Model saved to: $DEST")
PYEOF
