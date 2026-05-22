"""
DeepScout — AI Research Assistant
Entry point: initializes the agent and starts the terminal UI.

Usage:
    python main.py
    python main.py --model gpt-4o
    python main.py --research "quantum computing"
"""

import argparse
import logging
import os
import sys

# Prevent stale .pyc cache issues
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(__file__))

from core.config import config
from core.agent import DeepScoutAgent
from ui.terminal import run_chat_loop


def setup_logging():
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler("logs/deepscout.log", encoding="utf-8"),
        ],
    )
    for noisy in ("httpx", "httpcore", "openai", "chromadb", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.ERROR)


def parse_args():
    parser = argparse.ArgumentParser(
        description="DeepScout — Terminal AI Research Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --model gpt-4o
  python main.py --research "artificial intelligence trends 2025"
        """,
    )
    parser.add_argument(
        "--model",
        default=None,
        help="OpenAI model name to use (overrides .env, e.g. gpt-4o)",
    )
    parser.add_argument(
        "--research",
        metavar="TOPIC",
        default=None,
        help="Run a single research query and exit",
    )
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    if args.model:
        config.openai_model = args.model

    # Ensure required directories exist
    for path in [config.vectorstore_path, config.conversations_path, config.data_path]:
        os.makedirs(path, exist_ok=True)

    # Initialize agent
    agent = DeepScoutAgent()

    # One-shot research mode (non-interactive)
    if args.research:
        from rich.console import Console
        from ui.panels import print_research_header
        c = Console()
        print_research_header(args.research)
        for token in agent.research_stream(args.research):
            c.print(token, end="", markup=True, highlight=False)
        c.print()
        return

    # Interactive chat loop
    run_chat_loop(agent)


if __name__ == "__main__":
    main()
