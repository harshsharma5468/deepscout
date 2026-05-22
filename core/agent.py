"""
DeepScout Agent — the brain of the application.
Orchestrates LLM, memory, RAG, and tools into a unified chat + research loop.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Iterator

from core.config import config
from core.llm import LLMProvider, Message, get_llm_provider
from core.memory import MemoryStore
from core.rag import DocumentStore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are DeepScout, an advanced AI research assistant running in the terminal.
You are helpful, precise, and thorough. You cite sources when available.
When given document context or web search results, use them to ground your answers.
Format responses in clean Markdown. Be concise but complete."""


class ConversationHistory:
    """Manages in-memory + disk-persisted conversation turns."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.messages: list[Message] = []
        self._path = Path(config.conversations_path) / f"{session_id}.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def add(self, role: str, content: str):
        self.messages.append(Message(role=role, content=content))
        self._save()

    def get_context_window(self, max_turns: int = 20) -> list[Message]:
        """Return last N turns to keep context window manageable."""
        return self.messages[-max_turns * 2 :]

    def clear(self):
        self.messages = []
        self._save()

    def _save(self):
        data = [m.to_dict() for m in self.messages]
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def _load(self):
        if self._path.exists():
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.messages = [Message(**d) for d in data]
            except Exception:
                self.messages = []

    def list_sessions(self) -> list[str]:
        conv_dir = Path(config.conversations_path)
        if not conv_dir.exists():
            return []
        return [p.stem for p in conv_dir.glob("*.json")]


class DeepScoutAgent:
    """
    Main agent class.
    Handles chat, RAG-augmented chat, and deep research workflows.
    """

    def __init__(self):
        self.session_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        self.history = ConversationHistory(self.session_id)
        self.memory = MemoryStore()
        self.doc_store = DocumentStore()
        self._llm: LLMProvider | None = None
        self._current_model: str = config.openai_model

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = get_llm_provider(self._current_model)
        return self._llm

    def switch_model(self, model: str):
        """Hot-swap the OpenAI model at runtime."""
        self._current_model = model
        config.openai_model = model
        self._llm = get_llm_provider(model)
        logger.info("Switched to model: %s", model)

    # ------------------------------------------------------------------
    # Core chat
    # ------------------------------------------------------------------

    def chat_stream(self, user_input: str, use_rag: bool = True) -> Iterator[str]:
        """
        Stream a response to user_input.
        Optionally augments with RAG context from documents and memory.
        """
        # 1. Retrieve relevant memory
        memory_context = self._build_memory_context(user_input)

        # 2. Retrieve relevant document chunks
        doc_context = self.doc_store.build_context(user_input) if use_rag else ""

        # 3. Build system message with context
        system_content = SYSTEM_PROMPT
        if memory_context:
            system_content += f"\n\n## Relevant Memory\n{memory_context}"
        if doc_context:
            system_content += f"\n\n## Document Context\n{doc_context}"

        # 4. Build message list
        messages = [Message(role="system", content=system_content)]
        messages += self.history.get_context_window()
        messages.append(Message(role="user", content=user_input))

        # 5. Stream response
        full_response = ""
        for token in self.llm.chat_stream(messages):
            full_response += token
            yield token

        # 6. Persist to history and memory
        self.history.add("user", user_input)
        self.history.add("assistant", full_response)
        self.memory.add(
            f"User: {user_input}\nAssistant: {full_response[:500]}",
            metadata={"source": "conversation", "session": self.session_id},
        )

    def _build_memory_context(self, query: str) -> str:
        results = self.memory.search(query, top_k=3)
        if not results:
            return ""
        parts = [r["text"] for r in results if r["distance"] < 0.5]
        return "\n---\n".join(parts[:3])

    # ------------------------------------------------------------------
    # Deep research
    # ------------------------------------------------------------------

    def research_stream(self, topic: str) -> Iterator[str]:
        """
        Full deep-research pipeline:
        1. Web search
        2. Multi-source synthesis
        3. Structured report generation with citations
        """
        from tools.web_search import web_search_tool
        from tools.research import synthesize_research

        yield f"🔍 Researching: **{topic}**\n\n"

        # Step 1: Initial search
        yield "📡 Searching the web...\n"
        search_results = web_search_tool(topic, max_results=config.max_search_results)

        if not search_results:
            yield "⚠️ No search results found. Check your TAVILY_API_KEY.\n"
            return

        yield f"✅ Found {len(search_results)} sources\n\n"

        # Step 2: Follow-up searches for depth
        follow_up_results = []
        if config.research_depth > 1:
            follow_up_queries = self._generate_follow_up_queries(topic, search_results)
            for fq in follow_up_queries[: config.research_depth - 1]:
                yield f"🔎 Follow-up: *{fq}*\n"
                extra = web_search_tool(fq, max_results=3)
                follow_up_results.extend(extra)

        all_results = search_results + follow_up_results
        yield f"\n📚 Total sources gathered: {len(all_results)}\n\n"
        yield "---\n\n"

        # Step 3: Generate structured report via LLM
        yield "✍️ Generating research report...\n\n"
        yield from synthesize_research(topic, all_results, self.llm)

        # Step 4: Save to memory
        summary_text = f"Research on '{topic}': {len(all_results)} sources analyzed."
        self.memory.add(summary_text, metadata={"source": "research", "topic": topic})

    def _generate_follow_up_queries(self, topic: str, results: list[dict]) -> list[str]:
        """Use LLM to generate follow-up search queries for deeper research."""
        snippets = "\n".join(r.get("content", "")[:200] for r in results[:3])
        prompt = (
            f"Given this research topic: '{topic}'\n"
            f"And these initial findings:\n{snippets}\n\n"
            f"Generate {config.research_depth - 1} specific follow-up search queries "
            f"to deepen the research. Return only the queries, one per line."
        )
        messages = [
            Message(role="system", content="You are a research assistant. Generate concise search queries."),
            Message(role="user", content=prompt),
        ]
        response = self.llm.chat(messages)
        queries = [q.strip("•-– ").strip() for q in response.strip().split("\n") if q.strip()]
        return queries[: config.research_depth - 1]

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    def upload_document(self, path: str) -> int:
        """Ingest a document into the vector store. Returns chunk count."""
        return self.doc_store.ingest(path)

    def list_documents(self) -> list[str]:
        return self.doc_store.list_documents()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def clear_history(self):
        self.history.clear()

    def get_memory_stats(self) -> dict:
        return {
            "memory_entries": self.memory.count(),
            "document_chunks": self.doc_store.count(),
            "documents": self.doc_store.list_documents(),
            "conversation_turns": len(self.history.messages),
        }

    def list_available_models(self) -> dict:
        try:
            openai_models = get_llm_provider().list_models()
        except Exception:
            openai_models = ["(OpenAI key not configured)"]
        return {"openai": openai_models}
