"""
Configuration management for DeepScout.
Loads environment variables and provides typed settings across the app.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # LLM (OpenAI only)
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    # Embeddings
    embedding_model: str = "text-embedding-3-small"

    # Search
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))

    # Paths
    vectorstore_path: str = field(default_factory=lambda: os.path.join(os.path.dirname(__file__), "..", "vectorstore"))
    conversations_path: str = field(default_factory=lambda: os.path.join(os.path.dirname(__file__), "..", "conversations"))
    data_path: str = field(default_factory=lambda: os.path.join(os.path.dirname(__file__), "..", "data"))

    # RAG
    chunk_size: int = 800
    chunk_overlap: int = 100
    top_k_retrieval: int = 5

    # Research
    max_search_results: int = 6
    research_depth: int = 3

    # Memory
    memory_collection: str = "deepscout_memory"
    docs_collection: str = "deepscout_docs"

    def validate(self) -> list[str]:
        """Return list of missing critical config keys."""
        warnings = []
        if not self.openai_api_key:
            warnings.append("OPENAI_API_KEY is not set")
        if not self.tavily_api_key:
            warnings.append("TAVILY_API_KEY is not set (web search disabled)")
        return warnings


# Singleton
config = Config()
