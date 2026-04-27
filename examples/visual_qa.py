#!/usr/bin/env python3
"""
examples/visual_qa.py
=======================
Interactive multi-turn visual QA conversation loop.

Run:
    python examples/visual_qa.py --image photo.jpg
    python examples/visual_qa.py --image https://example.com/img.jpg --backend gpt4v
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from multimodal_assistant import MultiModalAssistant

BANNER = """
╔══════════════════════════════════════════════════════╗
║          MultiModal Assistant — Visual QA            ║
║   Type your question. Type 'exit' to quit.           ║
╚══════════════════════════════════════════════════════╝
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Visual QA")
    parser.add_argument("--image", required=True, help="Path or URL to an image")
    parser.add_argument("--backend", default="llava", choices=["llava", "clip", "gpt4v"])
    args = parser.parse_args()

    print(BANNER)
    print(f"🔌 Loading '{args.backend}' backend...")
    assistant = MultiModalAssistant(backend=args.backend)

    print(f"🖼️  Loaded image: {args.image}")
    print("\n💬 Starting conversation. Ask anything about the image.\n")

    session = assistant.start_chat(image=args.image)

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Goodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "bye"}:
            print("👋 Goodbye!")
            break

        reply = session.send(question)
        print(f"\nAssistant: {reply}\n")

    # Print history summary
    history = session.get_history()
    print(f"\n📝 Conversation summary: {len(history) // 2} exchange(s)")


if __name__ == "__main__":
    main()
