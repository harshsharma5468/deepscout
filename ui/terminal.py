"""
Terminal interaction loop for DeepScout.
Handles command parsing, input/output, and routing to agent functions.
"""

from __future__ import annotations

import logging
import os
import sys

from rich.console import Console
from rich.prompt import Prompt

from core.agent import DeepScoutAgent
from core.config import config
from ui.panels import (
    console,
    print_logo,
    print_welcome,
    print_help,
    print_user_message,
    print_assistant_header,
    print_assistant_footer,
    print_research_header,
    print_memory_stats,
    print_models,
    print_history,
    print_success,
    print_error,
    print_info,
    print_warning,
)
from ui.streaming import stream_markdown, stream_raw

logger = logging.getLogger(__name__)

# Tracks the last research output for /export
_last_research: dict = {"topic": "", "content": ""}


def get_prompt_text() -> str:
    """Build the input prompt string."""
    return f"[bold bright_cyan]You[/bold bright_cyan] [dim](OpenAI/{config.openai_model})[/dim] › "


def handle_command(cmd: str, agent: DeepScoutAgent) -> bool:
    """
    Parse and execute a slash command.
    Returns True to continue the loop, False to exit.
    """
    parts = cmd.strip().split(None, 2)
    command = parts[0].lower()

    # /exit /quit
    if command in ("/exit", "/quit"):
        console.print("\n[bold cyan]Goodbye! Happy researching. 👋[/bold cyan]\n")
        return False

    # /help
    elif command == "/help":
        print_help()

    # /clear
    elif command == "/clear":
        agent.clear_history()
        os.system("cls" if sys.platform == "win32" else "clear")
        print_logo()
        print_success("Conversation history cleared.")

    # /memory
    elif command == "/memory":
        stats = agent.get_memory_stats()
        print_memory_stats(stats)

    # /models
    elif command == "/models":
        with console.status("[cyan]Fetching available models...[/cyan]"):
            models = agent.list_available_models()
        print_models(models)

    # /history
    elif command == "/history":
        print_history(agent.history.messages)

    # /docs
    elif command == "/docs":
        docs = agent.list_documents()
        if docs:
            print_info(f"Loaded documents ({len(docs)}):")
            for d in docs:
                console.print(f"  [cyan]•[/cyan] {d}")
        else:
            print_info("No documents loaded. Use /upload <path> to add one.")

    # /upload <path>
    elif command == "/upload":
        if len(parts) < 2:
            print_error("Usage: /upload <file_path>")
        else:
            path = parts[1].strip().strip('"')
            with console.status(f"[cyan]Ingesting {os.path.basename(path)}...[/cyan]"):
                try:
                    chunks = agent.upload_document(path)
                    print_success(f"Ingested {chunks} chunks from '{os.path.basename(path)}'")
                except FileNotFoundError:
                    print_error(f"File not found: {path}")
                except ValueError as e:
                    print_error(str(e))
                except Exception as e:
                    print_error(f"Upload failed: {e}")

    # /research <topic>
    elif command == "/research":
        if len(parts) < 2:
            print_error("Usage: /research <topic>")
        else:
            topic = " ".join(parts[1:]).strip('"')
            _run_research(topic, agent)

    # /model <model>
    elif command == "/model":
        if len(parts) < 2:
            print_error("Usage: /model <model_name>  (e.g. /model gpt-4o)")
        else:
            model = parts[1]
            agent.switch_model(model)
            print_success(f"Switched to OpenAI / {model}")

    # /export
    elif command == "/export":
        if not _last_research["content"]:
            print_warning("No research to export. Run /research first.")
        else:
            from tools.research import export_research_to_markdown
            docs_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
            os.makedirs(docs_dir, exist_ok=True)
            path = export_research_to_markdown(
                _last_research["topic"],
                _last_research["content"],
                output_dir=docs_dir,
            )
            print_success(f"Research exported to: {path}")

    else:
        print_warning(f"Unknown command: {command}. Type /help for available commands.")

    return True


def _run_research(topic: str, agent: DeepScoutAgent):
    """Execute the deep research pipeline with live streaming output."""
    global _last_research
    print_research_header(topic)

    full_content = ""
    try:
        for token in agent.research_stream(topic):
            console.print(token, end="", markup=True, highlight=False)
            full_content += token
        console.print("\n")
        _last_research = {"topic": topic, "content": full_content}
        print_info("Research complete. Use /export to save as Markdown.")
    except KeyboardInterrupt:
        console.print("\n[yellow]Research interrupted.[/yellow]")
    except Exception as e:
        print_error(f"Research failed: {e}")
        logger.exception("Research error")


def run_chat_loop(agent: DeepScoutAgent):
    """Main interactive chat loop."""
    print_logo()
    warnings = config.validate()
    print_welcome(warnings)

    while True:
        try:
            # Get user input
            user_input = Prompt.ask(get_prompt_text()).strip()

            if not user_input:
                continue

            # Route slash commands
            if user_input.startswith("/"):
                should_continue = handle_command(user_input, agent)
                if not should_continue:
                    break
                continue

            # Regular chat
            print_user_message(user_input)
            print_assistant_header()

            try:
                stream_markdown(agent.chat_stream(user_input))
            except KeyboardInterrupt:
                console.print("\n[yellow]Response interrupted.[/yellow]")
            except Exception as e:
                print_error(f"Chat error: {e}")
                logger.exception("Chat error")

            print_assistant_footer()

        except KeyboardInterrupt:
            console.print("\n[dim]Use /exit to quit.[/dim]")
        except EOFError:
            # Handle piped input / non-interactive mode
            break
