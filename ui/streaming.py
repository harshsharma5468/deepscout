"""
Streaming output handler using Rich.
Renders tokens progressively with Markdown support.
"""

from __future__ import annotations

import sys
import time
from typing import Iterator

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.text import Text
from rich.spinner import Spinner
from rich.panel import Panel

console = Console(highlight=False)


def stream_markdown(token_iter: Iterator[str], title: str = "") -> str:
    """
    Stream tokens and render the accumulated text as live Markdown.
    Returns the full response string.
    """
    full_text = ""
    with Live(
        Markdown(""),
        console=console,
        refresh_per_second=12,
        vertical_overflow="visible",
    ) as live:
        for token in token_iter:
            full_text += token
            try:
                live.update(Markdown(full_text))
            except Exception:
                live.update(Text(full_text))
    return full_text


def stream_raw(token_iter: Iterator[str]) -> str:
    """
    Stream tokens directly to stdout without Markdown rendering.
    Useful for research mode where we want to see progress.
    """
    full_text = ""
    for token in token_iter:
        full_text += token
        console.print(token, end="", markup=False, highlight=False)
        sys.stdout.flush()
    console.print()  # newline at end
    return full_text


def show_spinner(message: str, duration: float = 1.0):
    """Show a spinner with a message for a fixed duration."""
    with console.status(f"[bold cyan]{message}[/]", spinner="dots"):
        time.sleep(duration)


def print_thinking(message: str = "Thinking..."):
    """Show a brief thinking indicator."""
    console.print(f"\n[dim italic]{message}[/dim italic]")
