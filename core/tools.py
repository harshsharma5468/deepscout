"""
Tool registry — maps tool names to callable implementations.
Each tool is a simple callable: tool(input: str) -> str
"""

from __future__ import annotations
import logging
from typing import Callable

logger = logging.getLogger(__name__)

# Registry: name -> (callable, description)
_REGISTRY: dict[str, tuple[Callable[[str], str], str]] = {}


def register_tool(name: str, description: str):
    """Decorator to register a function as a named tool."""
    def decorator(fn: Callable[[str], str]):
        _REGISTRY[name] = (fn, description)
        return fn
    return decorator


def get_tool(name: str) -> Callable[[str], str] | None:
    entry = _REGISTRY.get(name)
    return entry[0] if entry else None


def list_tools() -> list[dict]:
    return [{"name": k, "description": v[1]} for k, v in _REGISTRY.items()]


def run_tool(name: str, input_text: str) -> str:
    tool_fn = get_tool(name)
    if not tool_fn:
        return f"[Tool '{name}' not found]"
    try:
        return tool_fn(input_text)
    except Exception as e:
        logger.error("Tool '%s' error: %s", name, e)
        return f"[Tool error: {e}]"
