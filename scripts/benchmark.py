#!/usr/bin/env python
"""
Throughput and latency benchmarking tool.

Usage:
    python scripts/benchmark.py --requests 50 --concurrency 5
"""
from __future__ import annotations

import asyncio
import base64
import io
import statistics
import time

import httpx
import typer
from PIL import Image

cli = typer.Typer()


def _make_image_b64() -> str:
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


async def run_benchmark(
    server_url: str,
    n_requests: int,
    concurrency: int,
    endpoint: str,
) -> None:
    b64 = _make_image_b64()
    if endpoint == "chat":
        payload = {"image_base64": b64, "prompt": "Describe this image briefly."}
        url = f"{server_url}/chat"
    else:
        payload = {"image_base64": b64, "style": "brief"}
        url = f"{server_url}/caption"

    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []

    async def single_request() -> None:
        async with sem:
            t0 = time.perf_counter()
            async with httpx.AsyncClient(timeout=120) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
            latencies.append((time.perf_counter() - t0) * 1000)

    typer.echo(f"Benchmarking {n_requests} requests to {url} (concurrency={concurrency})…")
    wall_t0 = time.perf_counter()
    await asyncio.gather(*[single_request() for _ in range(n_requests)])
    wall_elapsed = time.perf_counter() - wall_t0

    typer.echo(f"\n{'─'*40}")
    typer.echo(f"  Requests    : {n_requests}")
    typer.echo(f"  Concurrency : {concurrency}")
    typer.echo(f"  Total time  : {wall_elapsed:.2f}s")
    typer.echo(f"  Throughput  : {n_requests / wall_elapsed:.1f} req/s")
    typer.echo(f"  Latency p50 : {statistics.median(latencies):.0f} ms")
    typer.echo(f"  Latency p95 : {sorted(latencies)[int(len(latencies) * 0.95)]:.0f} ms")
    typer.echo(f"  Latency p99 : {sorted(latencies)[int(len(latencies) * 0.99)]:.0f} ms")
    typer.echo(f"{'─'*40}\n")


@cli.command()
def main(
    server_url: str = typer.Option("http://localhost:8000", "--server-url"),
    requests: int = typer.Option(50, "--requests", "-n"),
    concurrency: int = typer.Option(5, "--concurrency", "-c"),
    endpoint: str = typer.Option("chat", "--endpoint", help="chat or caption"),
) -> None:
    asyncio.run(run_benchmark(server_url, requests, concurrency, endpoint))


if __name__ == "__main__":
    cli()
