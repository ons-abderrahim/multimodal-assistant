#!/usr/bin/env python
"""
Offline batch inference script.

Usage:
    python scripts/batch_infer.py \
        --input  data/questions.jsonl \
        --output data/answers.jsonl \
        --backend mock
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Optional

import httpx
import typer

cli = typer.Typer()


async def process_batch(
    records: list[dict],
    server_url: str,
    concurrency: int,
) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)
    results: list[dict] = []

    async def process_one(rec: dict) -> dict:
        async with sem:
            payload = {
                "image_url": rec.get("image_url"),
                "image_base64": rec.get("image_base64"),
                "prompt": rec.get("prompt", "Describe this image."),
            }
            payload = {k: v for k, v in payload.items() if v is not None}
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(f"{server_url}/chat", json=payload)
                resp.raise_for_status()
            return {**rec, "answer": resp.json()["answer"]}

    tasks = [process_one(r) for r in records]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    return [r for r in results if isinstance(r, dict)]


@cli.command()
def main(
    input_path: Path = typer.Option(..., "--input", "-i"),
    output_path: Path = typer.Option(..., "--output", "-o"),
    server_url: str = typer.Option("http://localhost:8000", "--server-url"),
    concurrency: int = typer.Option(4, "--concurrency"),
) -> None:
    """Run batch inference against the running MMA server."""
    records = [json.loads(l) for l in input_path.read_text().splitlines() if l.strip()]
    typer.echo(f"Processing {len(records)} records with concurrency={concurrency}…")

    t0 = time.perf_counter()
    results = asyncio.run(process_batch(records, server_url, concurrency))
    elapsed = time.perf_counter() - t0

    output_path.write_text("\n".join(json.dumps(r) for r in results))
    typer.echo(f"Done. {len(results)} results written to {output_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    cli()
