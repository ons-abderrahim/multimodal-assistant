# Backend Setup Guide

## 🔵 Mock (Default)

No dependencies. Instant deterministic responses. Perfect for development and CI.

```yaml
backend:
  default: mock
```

---

## 🟣 LLaVA (Local GPU)

### Requirements
- Python 3.10+, CUDA 11.8+ (or ROCm / MPS for AMD / Apple Silicon)
- Minimum VRAM: 8 GB (with 4-bit quantization)

### Install

```bash
pip install -e ".[llava]"
pip install flash-attn --no-build-isolation   # optional, faster attention
```

### Download weights

```bash
bash scripts/download_model.sh liuhaotian/llava-v1.5-7b
```

Or let the server auto-download on first run (requires ~14 GB disk space).

### Config

```yaml
backend:
  default: llava

llava:
  model_path: liuhaotian/llava-v1.5-7b   # or llava-v1.5-13b, llava-v1.6-34b
  load_4bit: true                          # 4-bit NF4 quantization via bitsandbytes
  device: cuda
```

### VRAM Requirements

| Model | FP16 | 8-bit | 4-bit |
|---|---|---|---|
| LLaVA-1.5-7B  | 14 GB | 10 GB | 8 GB  |
| LLaVA-1.5-13B | 28 GB | 16 GB | 12 GB |
| LLaVA-1.6-34B | 68 GB | 40 GB | 24 GB |

### Apple Silicon (MPS)

```yaml
llava:
  device: mps
  load_4bit: false   # 4-bit quantization not supported on MPS
```

---

## 🟡 GPT-4 Vision (OpenAI API)

### Requirements
- `OPENAI_API_KEY` environment variable

### Install

```bash
pip install -e ".[gpt4v]"
export OPENAI_API_KEY=sk-...
```

### Config

```yaml
backend:
  default: gpt4v

gpt4v:
  model: gpt-4o        # gpt-4o | gpt-4-turbo
  max_tokens: 1024
```

### Pricing (approximate)
- GPT-4o: ~$0.005 per image + text tokens
- Use `max_tokens` to cap costs

---

## 🟢 CLIP (Zero-Shot Classification)

CLIP performs image-text similarity scoring rather than free-form generation. It is best used for classification tasks where you supply candidate labels.

### Install

```bash
pip install -e ".[clip]"
```

### Config

```yaml
backend:
  default: clip

clip:
  model_name: ViT-L/14     # RN50 | ViT-B/32 | ViT-L/14 | ViT-L/14@336px
  candidate_labels:         # leave empty to use built-in defaults
    - "a photo of a cat"
    - "a photo of a dog"
    - "a photo of a car"
```

### Usage tip

In `/chat`, the `prompt` field is interpreted as a comma-separated list of candidate labels. If it contains no commas, the configured `candidate_labels` are used instead.

```json
{ "image_url": "...", "prompt": "cat, dog, bird, fish" }
```
