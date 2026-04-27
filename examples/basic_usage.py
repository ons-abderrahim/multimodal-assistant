#!/usr/bin/env python3
"""
examples/basic_usage.py
========================
Hello world for the MultiModal Assistant.

Run:
    python examples/basic_usage.py --image path/to/image.jpg
    python examples/basic_usage.py --image https://example.com/photo.jpg
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from multimodal_assistant import MultiModalAssistant


def main() -> None:
    parser = argparse.ArgumentParser(description="Basic MultiModal Assistant demo")
    parser.add_argument("--image", required=True, help="Path or URL to an image")
    parser.add_argument(
        "--backend",
        default="llava",
        choices=["llava", "clip", "gpt4v"],
        help="Model backend",
    )
    args = parser.parse_args()

    print(f"\n🔌 Loading '{args.backend}' backend...")
    assistant = MultiModalAssistant(backend=args.backend)

    print(f"🖼️  Image: {args.image}")
    print("\n📝 Generating caption...\n")

    caption = assistant.caption(args.image)
    print(f"Caption: {caption}")

    print("\n❓ Asking a question...\n")
    answer = assistant.ask(args.image, question="What is the main subject of this image?")
    print(f"Answer:  {answer}")


if __name__ == "__main__":
    main()
