#!/usr/bin/env bash
# scripts/download_models.sh
# ─────────────────────────────────────────────────────────────────────────────
# Download model weights from HuggingFace Hub.
#
# Usage:
#   bash scripts/download_models.sh --model llava-1.6-mistral-7b
#   bash scripts/download_models.sh --model clip
#   bash scripts/download_models.sh --all
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

WEIGHTS_DIR="${WEIGHTS_DIR:-./weights}"
HF_TOKEN="${HF_TOKEN:-}"

# ── Colour output ─────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'
BLUE='\033[0;34m'; NC='\033[0m'
info()    { echo -e "${BLUE}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

# ── Model registry ────────────────────────────────────────────────────────────
declare -A MODEL_IDS=(
  ["llava-1.6-mistral-7b"]="llava-hf/llava-v1.6-mistral-7b-hf"
  ["llava-1.6-vicuna-13b"]="llava-hf/llava-v1.6-vicuna-13b-hf"
  ["llava-1.5-7b"]="llava-hf/llava-1.5-7b-hf"
  ["clip"]="openai/clip-vit-large-patch14"
)

# ── CLI parsing ───────────────────────────────────────────────────────────────
MODEL=""
DOWNLOAD_ALL=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --model) MODEL="$2"; shift 2 ;;
    --all)   DOWNLOAD_ALL=true; shift ;;
    --dir)   WEIGHTS_DIR="$2"; shift 2 ;;
    *) error "Unknown argument: $1" ;;
  esac
done

[[ -z "$MODEL" && "$DOWNLOAD_ALL" == "false" ]] && \
  error "Specify --model <name> or --all.\nAvailable: ${!MODEL_IDS[*]}"

# ── Check huggingface_hub ─────────────────────────────────────────────────────
if ! python3 -c "import huggingface_hub" 2>/dev/null; then
  info "Installing huggingface_hub..."
  pip install -q huggingface_hub
fi

mkdir -p "$WEIGHTS_DIR"

# ── Download function ─────────────────────────────────────────────────────────
download_model() {
  local name="$1"
  local hf_id="${MODEL_IDS[$name]:-}"

  [[ -z "$hf_id" ]] && error "Unknown model: '$name'. Available: ${!MODEL_IDS[*]}"

  local dest="$WEIGHTS_DIR/$name"
  if [[ -d "$dest" ]]; then
    warn "Model '$name' already exists at $dest — skipping."
    return
  fi

  info "Downloading '$name' (${hf_id}) → $dest"

  HF_ARGS=("--repo-id" "$hf_id" "--local-dir" "$dest" "--local-dir-use-symlinks" "False")
  [[ -n "$HF_TOKEN" ]] && HF_ARGS+=("--token" "$HF_TOKEN")

  python3 -c "
from huggingface_hub import snapshot_download
snapshot_download($(printf '"%s", ' "${HF_ARGS[@]}" | sed 's/, *$//'))
"
  success "Downloaded '$name' to $dest"
}

# ── Execute ───────────────────────────────────────────────────────────────────
if [[ "$DOWNLOAD_ALL" == "true" ]]; then
  for name in "${!MODEL_IDS[@]}"; do
    download_model "$name"
  done
else
  download_model "$MODEL"
fi

echo ""
success "All requested models are ready in $WEIGHTS_DIR"
