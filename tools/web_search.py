"""
Web search tool using Tavily API.
Returns structured results with title, URL, content snippet, and score.
"""

from __future__ import annotations

import logging
import requests

from core.config import config
from core.tools import register_tool

logger = logging.getLogger(__name__)

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def web_search_tool(query: str, max_results: int = None) -> list[dict]:
    """
    Search the web using Tavily and return structured results.
    Each result: {title, url, content, score}
    """
    max_results = max_results or config.max_search_results

    if not config.tavily_api_key:
        logger.warning("TAVILY_API_KEY not set — web search disabled.")
        return []

    payload = {
        "api_key": config.tavily_api_key,
        "query": query,
        "search_depth": "advanced",
        "include_answer": True,
        "include_raw_content": False,
        "max_results": max_results,
    }

    try:
        resp = requests.post(TAVILY_SEARCH_URL, json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        results = []
        for item in data.get("results", []):
            results.append({
                "title": item.get("title", "Untitled"),
                "url": item.get("url", ""),
                "content": item.get("content", ""),
                "score": item.get("score", 0.0),
            })

        # Also include Tavily's own answer if present
        if data.get("answer"):
            results.insert(0, {
                "title": "Tavily Summary",
                "url": "",
                "content": data["answer"],
                "score": 1.0,
            })

        return results

    except requests.exceptions.Timeout:
        logger.error("Tavily search timed out.")
        return []
    except Exception as e:
        logger.error("Tavily search error: %s", e)
        return []


def format_search_results(results: list[dict]) -> str:
    """Format search results as a readable string for LLM context."""
    if not results:
        return "No search results found."
    parts = []
    for i, r in enumerate(results, 1):
        url_line = f"URL: {r['url']}" if r["url"] else ""
        parts.append(
            f"[{i}] {r['title']}\n{url_line}\n{r['content'][:600]}"
        )
    return "\n\n".join(parts)


# Register as a simple string tool
@register_tool("web_search", "Search the web for current information on a topic")
def _web_search_str(query: str) -> str:
    results = web_search_tool(query)
    return format_search_results(results)
