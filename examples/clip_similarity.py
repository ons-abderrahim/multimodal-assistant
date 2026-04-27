#!/usr/bin/env python3
"""
examples/clip_similarity.py
=============================
Demonstrate CLIP image-text similarity scoring.

Run:
    python examples/clip_similarity.py --image photo.jpg --labels "cat,dog,bird,car"
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from multimodal_assistant import MultiModalAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description="CLIP image-text similarity demo")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--labels",
        default="a photo of a cat,a photo of a dog,a photo of a car,a photo of a person",
        help="Comma-separated text labels",
    )
    args = parser.parse_args()

    labels = [l.strip() for l in args.labels.split(",")]

    print("🔌 Loading CLIP backend...")
    assistant = MultiModalAssistant(backend="clip")

    print(f"\n🖼️  Image: {args.image}")
    print(f"📋 Labels: {labels}\n")

    scores = assistant.similarity(args.image, labels)

    # Sort by descending confidence
    ranked = sorted(zip(labels, scores), key=lambda x: x[1], reverse=True)

    print("📊 Similarity scores (sorted):")
    for label, score in ranked:
        bar = "█" * int(score * 40)
        print(f"  {score:5.1%}  {bar:<40}  {label}")

    best_label, best_score = ranked[0]
    print(f"\n✅ Best match: '{best_label}' ({best_score:.1%} confidence)")


if __name__ == "__main__":
    main()
