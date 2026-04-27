#!/usr/bin/env python3
"""
examples/image_captioning.py
==============================
Batch-caption every image in a directory and save results to a CSV.

Run:
    python examples/image_captioning.py --dir ./images/ --output captions.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from multimodal_assistant import MultiModalAssistant

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch image captioning")
    parser.add_argument("--dir", required=True, help="Directory of images")
    parser.add_argument("--output", default="captions.csv")
    parser.add_argument("--backend", default="llava", choices=["llava", "clip", "gpt4v"])
    parser.add_argument("--prompt", default="Describe this image in one sentence.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    image_dir = Path(args.dir)
    if not image_dir.exists():
        print(f"❌ Directory not found: {image_dir}")
        sys.exit(1)

    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in SUPPORTED)
    if not paths:
        print(f"⚠️  No supported images found in {image_dir}")
        sys.exit(0)

    print(f"🔌 Loading '{args.backend}' backend...")
    assistant = MultiModalAssistant(backend=args.backend)

    print(f"🖼️  Found {len(paths)} images. Captioning...")
    t0 = time.perf_counter()

    captions = assistant.batch_caption(
        [str(p) for p in paths],
        prompt=args.prompt,
        max_workers=args.workers,
    )

    elapsed = time.perf_counter() - t0

    # Write CSV
    out_path = Path(args.output)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "caption"])
        for path, caption in zip(paths, captions):
            writer.writerow([path.name, caption])
            print(f"  ✓ {path.name}: {caption[:80]}{'...' if len(caption) > 80 else ''}")

    print(f"\n✅ Done! {len(paths)} images in {elapsed:.1f}s ({elapsed/len(paths):.2f}s each)")
    print(f"📄 Results saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
