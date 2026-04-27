"""
multimodal_assistant.__main__
================================
CLI entry point — invoked via ``python -m multimodal_assistant`` or
the ``multimodal-assistant`` console script.

Commands
--------
  caption   Generate a caption for an image
  ask       Answer a question about an image
  chat      Start an interactive multi-turn chat
  batch     Caption all images in a directory
  server    Launch the FastAPI API server
  ui        Launch the Gradio web UI
"""

from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.panel import Panel

console = Console()


@click.group()
@click.version_option(package_name="multimodal-assistant")
def main() -> None:
    """🤖 MultiModal Assistant — understand images with LLaVA, CLIP, and GPT-4 Vision."""


# ── caption ──────────────────────────────────────────────────────────────────


@main.command()
@click.option("--image", "-i", required=True, help="Image path or URL")
@click.option("--prompt", "-p", default=None, help="Optional style prompt")
@click.option("--backend", "-b", default="llava", type=click.Choice(["llava", "clip", "gpt4v"]))
def caption(image: str, prompt: str | None, backend: str) -> None:
    """Generate a caption for an image."""
    from multimodal_assistant import MultiModalAssistant

    with console.status(f"[bold green]Loading {backend} backend…"):
        assistant = MultiModalAssistant(backend=backend)

    with console.status("[bold green]Generating caption…"):
        result = assistant.caption(image, prompt=prompt)

    console.print(Panel(result, title="Caption", border_style="cyan"))


# ── ask ───────────────────────────────────────────────────────────────────────


@main.command()
@click.option("--image", "-i", required=True)
@click.option("--question", "-q", required=True)
@click.option("--backend", "-b", default="llava", type=click.Choice(["llava", "clip", "gpt4v"]))
def ask(image: str, question: str, backend: str) -> None:
    """Answer a question about an image."""
    from multimodal_assistant import MultiModalAssistant

    with console.status(f"[bold green]Loading {backend} backend…"):
        assistant = MultiModalAssistant(backend=backend)

    with console.status("[bold green]Thinking…"):
        answer = assistant.ask(image, question=question)

    console.print(f"\n[bold]Q:[/bold] {question}")
    console.print(Panel(answer, title="Answer", border_style="green"))


# ── chat ──────────────────────────────────────────────────────────────────────


@main.command()
@click.option("--image", "-i", default=None, help="Optional image for the session")
@click.option("--backend", "-b", default="llava", type=click.Choice(["llava", "clip", "gpt4v"]))
def chat(image: str | None, backend: str) -> None:
    """Start an interactive multi-turn conversation."""
    from multimodal_assistant import MultiModalAssistant

    with console.status(f"[bold green]Loading {backend} backend…"):
        assistant = MultiModalAssistant(backend=backend)

    session = assistant.start_chat(image=image)
    console.print("[bold cyan]MultiModal Chat[/bold cyan] — type 'exit' to quit\n")

    while True:
        try:
            user_input = click.prompt("You")
        except (click.Abort, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if user_input.lower() in {"exit", "quit"}:
            console.print("[dim]Goodbye![/dim]")
            break

        with console.status("[dim]Thinking…[/dim]"):
            reply = session.send(user_input)

        console.print(f"[bold green]Assistant:[/bold green] {reply}\n")


# ── batch ─────────────────────────────────────────────────────────────────────


@main.command()
@click.option("--dir", "-d", "directory", required=True, help="Directory of images")
@click.option("--prompt", "-p", default="Describe this image.")
@click.option("--output", "-o", default="captions.csv")
@click.option("--backend", "-b", default="llava", type=click.Choice(["llava", "clip", "gpt4v"]))
@click.option("--workers", "-w", default=4, type=int)
def batch(directory: str, prompt: str, output: str, backend: str, workers: int) -> None:
    """Caption all images in a directory."""
    import csv
    from pathlib import Path

    from multimodal_assistant import MultiModalAssistant

    image_dir = Path(directory)
    EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in EXTS)

    if not paths:
        console.print(f"[yellow]No images found in {directory}[/yellow]")
        return

    console.print(f"Found [bold]{len(paths)}[/bold] images")

    with console.status(f"[bold green]Loading {backend} backend…"):
        assistant = MultiModalAssistant(backend=backend)

    with console.status(f"[bold green]Captioning {len(paths)} images…"):
        captions = assistant.batch_caption(
            [str(p) for p in paths], prompt=prompt, max_workers=workers
        )

    out = Path(output)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "caption"])
        for path, cap in zip(paths, captions):
            writer.writerow([path.name, cap])

    console.print(f"[green]✓[/green] Saved {len(captions)} captions → [bold]{out}[/bold]")


# ── server ────────────────────────────────────────────────────────────────────


@main.command()
@click.option("--host", default="0.0.0.0")
@click.option("--port", default=8000, type=int)
@click.option("--reload", is_flag=True, default=False)
@click.option("--workers", default=1, type=int)
def server(host: str, port: int, reload: bool, workers: int) -> None:
    """Launch the FastAPI REST API server."""
    import uvicorn

    uvicorn.run(
        "multimodal_assistant.api.app:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers,
    )


# ── ui ────────────────────────────────────────────────────────────────────────


@main.command()
@click.option("--backend", "-b", default="llava", type=click.Choice(["llava", "clip", "gpt4v"]))
@click.option("--port", default=7860, type=int)
@click.option("--share", is_flag=True)
def ui(backend: str, port: int, share: bool) -> None:
    """Launch the Gradio web UI."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

    # Inline import to avoid import at module level
    import importlib.util

    app_path = Path(__file__).resolve().parent.parent.parent.parent / "app" / "gradio_app.py"
    if not app_path.exists():
        console.print("[red]gradio_app.py not found. Run from the project root.[/red]")
        sys.exit(1)

    spec = importlib.util.spec_from_file_location("gradio_app", app_path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]

    demo = module.build_ui()
    demo.launch(server_port=port, share=share)


if __name__ == "__main__":
    main()
