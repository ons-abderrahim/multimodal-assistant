#!/usr/bin/env python3
"""
examples/backend_comparison.py
================================
Run the same image + prompt through all three backends and print a side-by-side
comparison table.

Run:
    python examples/backend_comparison.py --image photo.jpg
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

BACKENDS = ["llava", "clip", "gpt4v"]


def run_backend(backend: str, image_path: str, prompt: str) -> tuple[str, float]:
    from multimodal_assistant import MultiModalAssistant

    t0 = time.perf_counter()
    try:
        assistant = MultiModalAssistant(backend=backend)
        result = assistant.caption(image_path, prompt=prompt)
    except Exception as exc:
        result = f"[Error: {exc}]"
    elapsed = time.perf_counter() - t0
    return result, elapsed


def print_table(rows: list[dict]) -> None:
    col_widths = {"Backend": 10, "Latency": 10, "Response": 65}
    header = (
        f"{'Backend':<{col_widths['Backend']}}  "
        f"{'Latency':>{col_widths['Latency']}}  "
        f"{'Response':<{col_widths['Response']}}"
    )
    sep = "─" * (sum(col_widths.values()) + 6)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for row in rows:
        resp = row["response"]
        # Wrap long responses
        words = resp.split()
        lines, current = [], []
        for word in words:
            current.append(word)
            if len(" ".join(current)) >= col_widths["Response"] - 3:
                lines.append(" ".join(current[:-1]))
                current = [word]
        if current:
            lines.append(" ".join(current))

        first_line = lines[0] if lines else ""
        print(
            f"{row['backend']:<{col_widths['Backend']}}  "
            f"{row['latency']:>{col_widths['Latency'] - 1}.2f}s  "
            f"{first_line:<{col_widths['Response']}}"
        )
        for extra in lines[1:]:
            print(
                f"{'':<{col_widths['Backend']}}  "
                f"{'':{col_widths['Latency']}}  "
                f"{extra:<{col_widths['Response']}}"
            )
        print()
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all backends on one image")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--prompt",
        default="Describe this image in two sentences.",
        help="Shared prompt for all backends",
    )
    parser.add_argument("--backends", nargs="+", default=BACKENDS, choices=BACKENDS)
    args = parser.parse_args()

    print(f"\n🖼️  Image:  {args.image}")
    print(f"📋 Prompt: {args.prompt}")
    print(f"🔌 Backends: {', '.join(args.backends)}\n")

    rows = []
    for backend in args.backends:
        print(f"  ⏳ Running {backend}...", end="", flush=True)
        response, latency = run_backend(backend, args.image, args.prompt)
        rows.append({"backend": backend, "latency": latency, "response": response})
        print(f" done ({latency:.2f}s)")

    print_table(rows)

    fastest = min(rows, key=lambda r: r["latency"])
    print(f"\n⚡ Fastest: {fastest['backend']} ({fastest['latency']:.2f}s)")


if __name__ == "__main__":
    main()
