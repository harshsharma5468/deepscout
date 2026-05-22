"""
File reader tool — reads local files and returns their text content.
Supports PDF, DOCX, TXT, HTML, Markdown.
"""

import os
import logging

from core.tools import register_tool
from core.rag import parse_document

logger = logging.getLogger(__name__)

MAX_CHARS = 8000  # Limit to avoid overwhelming the context window


@register_tool("file_reader", "Read and extract text from a local file (PDF, DOCX, TXT, etc.)")
def file_reader_tool(path: str) -> str:
    path = path.strip().strip('"').strip("'")
    if not os.path.exists(path):
        return f"File not found: {path}"
    try:
        text = parse_document(path)
        if not text.strip():
            return f"No text could be extracted from: {path}"
        if len(text) > MAX_CHARS:
            text = text[:MAX_CHARS] + f"\n\n... [truncated — {len(text)} total chars]"
        return text
    except Exception as e:
        logger.error("File reader error: %s", e)
        return f"Error reading file: {e}"
