# Fine-tuning Guide

## Fine-tune LLaVA on Custom Data

This guide walks through fine-tuning LLaVA-1.5 on your own image-text instruction dataset using LoRA.

### 1. Prepare Your Dataset

Create a JSON file with this structure:

```json
[
  {
    "id": "sample-001",
    "image": "images/sample001.jpg",
    "conversations": [
      { "from": "human", "value": "<image>\nWhat is the main object in this photo?" },
      { "from": "gpt",   "value": "The main object is a vintage red bicycle." }
    ]
  }
]
```

Place images in a folder referenced by the `image` field (relative to the data root).

### 2. Install Training Dependencies

```bash
pip install -e ".[llava]"
pip install deepspeed flash-attn --no-build-isolation
```

### 3. Launch LoRA Fine-tuning

```bash
deepspeed llava/train/train_mem.py \
  --lora_enable True \
  --lora_r 128 \
  --lora_alpha 256 \
  --model_name_or_path liuhaotian/llava-v1.5-7b \
  --version v1 \
  --data_path ./data/my_dataset.json \
  --image_folder ./data/images \
  --vision_tower openai/clip-vit-large-patch14-336 \
  --mm_projector_type mlp2x_gelu \
  --mm_vision_select_layer -2 \
  --mm_use_im_start_end False \
  --mm_use_im_patch_token False \
  --image_aspect_ratio pad \
  --group_by_modality_length True \
  --bf16 True \
  --output_dir ./checkpoints/my-llava-lora \
  --num_train_epochs 3 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --evaluation_strategy "no" \
  --save_strategy "steps" \
  --save_steps 500 \
  --learning_rate 2e-4 \
  --weight_decay 0. \
  --warmup_ratio 0.03 \
  --lr_scheduler_type "cosine" \
  --logging_steps 1 \
  --tf32 True \
  --model_max_length 2048 \
  --dataloader_num_workers 4 \
  --lazy_preprocess True \
  --deepspeed scripts/zero3.json
```

### 4. Load Your Fine-tuned Model

Update `configs/config.yaml`:

```yaml
llava:
  model_path: liuhaotian/llava-v1.5-7b   # base model
  model_base: null
  # For unmerged LoRA:
  # model_path: ./checkpoints/my-llava-lora
  # model_base: liuhaotian/llava-v1.5-7b
```

### 5. Merge LoRA Weights (Optional)

Merging reduces loading time and eliminates the need to pass `model_base`:

```bash
python -c "
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path
tokenizer, model, _, _ = load_pretrained_model(
    './checkpoints/my-llava-lora',
    'liuhaotian/llava-v1.5-7b',
    get_model_name_from_path('./checkpoints/my-llava-lora'),
)
model.save_pretrained('./checkpoints/my-llava-merged')
tokenizer.save_pretrained('./checkpoints/my-llava-merged')
"
```

## Tips

- Use at least **4×A100 (40G)** for 7B LoRA fine-tuning
- Increase `gradient_accumulation_steps` if you have less GPU memory
- Monitor loss with `tensorboard --logdir ./checkpoints/my-llava-lora/runs`
- For domain-specific tasks (medical, satellite, documents), start with 500–2000 examples
