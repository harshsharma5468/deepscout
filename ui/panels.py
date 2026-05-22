"""
Rich UI panels and components for DeepScout.
Provides consistent, beautiful terminal UI elements.
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.markdown import Markdown
from rich.columns import Columns
from rich.rule import Rule
from rich import box

console = Console()

# Color palette
COLORS = {
    "primary": "cyan",
    "secondary": "blue",
    "accent": "magenta",
    "success": "green",
    "warning": "yellow",
    "error": "red",
    "dim": "dim white",
    "user": "bright_cyan",
    "assistant": "bright_white",
}

LOGO = r"""
 ____                  ____                  _   
|  _ \  ___  ___ _ __ / ___|  ___ ___  _   _| |_ 
| | | |/ _ \/ _ \ '_ \\___ \ / __/ _ \| | | | __|
| |_| |  __/  __/ |_) |___) | (_| (_) | |_| | |_ 
|____/ \___|\___| .__/|____/ \___\___/ \__,_|\__|
                |_|                               
"""


def print_logo():
    """Print the DeepScout ASCII logo."""
    console.print(f"[bold cyan]{LOGO}[/bold cyan]")
    console.print(
        "[dim]  AI Research Assistant · Chat · Deep Research · RAG · Memory[/dim]\n"
    )


def print_welcome(config_warnings: list[str]):
    """Print the welcome panel with config status."""
    status_lines = []
    if config_warnings:
        for w in config_warnings:
            status_lines.append(f"[yellow]⚠  {w}[/yellow]")
    else:
        status_lines.append("[green]✓  All systems ready[/green]")

    status_lines.append("\n[dim]Type [bold]/help[/bold] for commands[/dim]")

    console.print(
        Panel(
            "\n".join(status_lines),
            title="[bold cyan]DeepScout[/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
    )
    console.print()


def print_user_message(text: str):
    """Render the user's message in a styled panel."""
    console.print(
        Panel(
            Text(text, style="bright_white"),
            title="[bold bright_cyan]You[/bold bright_cyan]",
            border_style="bright_cyan",
            padding=(0, 1),
        )
    )


def print_assistant_header():
    """Print the DeepScout response header."""
    console.print(
        Rule(title="[bold cyan]DeepScout[/bold cyan]", style="cyan"),
    )


def print_assistant_footer():
    """Print a subtle footer after the response."""
    console.print(Rule(style="dim"))
    console.print()


def print_research_header(topic: str):
    """Print the research mode header."""
    console.print()
    console.print(
        Panel(
            f"[bold white]🔬 Deep Research Mode[/bold white]\n[cyan]{topic}[/cyan]",
            border_style="magenta",
            padding=(1, 2),
        )
    )
    console.print()


def print_help():
    """Print the help panel with all commands."""
    table = Table(
        show_header=True,
        header_style="bold cyan",
        box=box.ROUNDED,
        border_style="dim",
        padding=(0, 1),
    )
    table.add_column("Command", style="bold yellow", width=22)
    table.add_column("Description", style="white")

    commands = [
        ("/help", "Show this help screen"),
        ("/clear", "Clear conversation history"),
        ("/exit or /quit", "Exit DeepScout"),
        ("/research <topic>", "Start deep research on a topic"),
        ("/upload <path>", "Upload a document for RAG (PDF, DOCX, TXT)"),
        ("/memory", "Show memory statistics"),
        ("/models", "List available LLM models"),
        ("/history", "Show recent conversation history"),
        ("/model <model>", "Switch OpenAI model (e.g. /model gpt-4o)"),
        ("/export", "Export last research to Markdown file"),
        ("/docs", "List ingested documents"),
        ("", ""),
        ("Any other text", "Chat with DeepScout"),
    ]

    for cmd, desc in commands:
        table.add_row(cmd, desc)

    console.print(
        Panel(
            table,
            title="[bold cyan]DeepScout Commands[/bold cyan]",
            border_style="cyan",
            padding=(1, 1),
        )
    )


def print_memory_stats(stats: dict):
    """Print memory and document statistics."""
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column("Key", style="bold cyan")
    table.add_column("Value", style="white")

    table.add_row("Memory entries", str(stats.get("memory_entries", 0)))
    table.add_row("Document chunks", str(stats.get("document_chunks", 0)))
    table.add_row("Conversation turns", str(stats.get("conversation_turns", 0)))

    docs = stats.get("documents", [])
    if docs:
        table.add_row("Loaded documents", "\n".join(f"  • {d}" for d in docs))
    else:
        table.add_row("Loaded documents", "[dim]None[/dim]")

    console.print(
        Panel(table, title="[bold cyan]Memory & Knowledge[/bold cyan]", border_style="cyan")
    )


def print_models(models: dict):
    """Print available models for each provider."""
    table = Table(box=box.ROUNDED, border_style="dim", show_header=True, header_style="bold cyan")
    table.add_column("Provider", style="bold yellow")
    table.add_column("Models", style="white")

    for provider, model_list in models.items():
        table.add_row(provider.upper(), "\n".join(f"  {m}" for m in model_list))

    console.print(
        Panel(table, title="[bold cyan]Available Models[/bold cyan]", border_style="cyan")
    )


def print_history(messages: list):
    """Print recent conversation history."""
    if not messages:
        console.print("[dim]No conversation history.[/dim]")
        return

    for msg in messages[-10:]:
        role = msg.role
        content = msg.content[:300] + ("..." if len(msg.content) > 300 else "")
        if role == "user":
            console.print(f"[bold bright_cyan]You:[/bold bright_cyan] {content}")
        elif role == "assistant":
            console.print(f"[bold cyan]DeepScout:[/bold cyan] {content}")
        console.print()


def print_success(message: str):
    console.print(f"[bold green]✓[/bold green] {message}")


def print_error(message: str):
    console.print(f"[bold red]✗[/bold red] {message}")


def print_info(message: str):
    console.print(f"[bold cyan]ℹ[/bold cyan] {message}")


def print_warning(message: str):
    console.print(f"[bold yellow]⚠[/bold yellow] {message}")
