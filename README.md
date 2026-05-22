# 🔬 DeepScout

> **Terminal AI Research Assistant** — ChatGPT + Perplexity + Deep Research, all in your terminal.

DeepScout is a production-ready, modular AI assistant that combines real-time web search, document RAG, semantic memory, and streaming LLM responses into a beautiful terminal interface.

---

## ✨ Features

| Feature | Description |
|---|---|
| 💬 **Streaming Chat** | ChatGPT-style token streaming with Markdown rendering |
| 🔬 **Deep Research** | Multi-source web research with structured reports & citations |
| 🧠 **Semantic Memory** | ChromaDB-backed long-term memory with embedding search |
| 📄 **Document RAG** | Upload PDFs, DOCX, TXT — ask questions from your documents |
| 🌐 **Web Search** | Tavily-powered real-time web search |
| 🤖 **Multi-Model** | OpenAI GPT-4o/mini + local Ollama models (llama3, mistral, deepseek-r1) |
| 🎨 **Beautiful UI** | Rich-powered panels, spinners, syntax highlighting |
| 💾 **Session Persistence** | Conversations saved to JSON automatically |
| 📤 **Research Export** | Export research reports to Markdown files |

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourname/deepscout
cd deepscout
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required keys:
- `OPENAI_API_KEY` — from [platform.openai.com](https://platform.openai.com)
- `TAVILY_API_KEY` — free at [tavily.com](https://tavily.com) (web search)

### 3. Run

```bash
python main.py
```

---

## 🛠 Installation

### Prerequisites

- Python 3.12+
- pip

### Full Install

```bash
pip install -r requirements.txt
```

### Using Ollama (Local Models)

1. Install Ollama: [ollama.ai](https://ollama.ai)
2. Pull a model: `ollama pull llama3`
3. Set in `.env`:
   ```
   LLM_PROVIDER=ollama
   OLLAMA_MODEL=llama3
   ```

---

## 📖 Usage

### Basic Chat

Just type your message and press Enter:

```
You › What is quantum entanglement?
```

### Deep Research

```
You › /research "future of artificial intelligence"
```

DeepScout will:
1. Search multiple web sources
2. Generate follow-up queries for depth
3. Synthesize a structured report with citations
4. Save findings to memory

### Document Q&A (RAG)

```
You › /upload /path/to/paper.pdf
You › What are the main conclusions of this paper?
```

### Switch Models

```
You › /model openai gpt-4o
You › /model ollama mistral
```

---

## 💻 Commands

| Command | Description |
|---|---|
| `/help` | Show all commands |
| `/clear` | Clear conversation history |
| `/exit` | Exit DeepScout |
| `/research <topic>` | Deep research on a topic |
| `/upload <path>` | Upload document for RAG |
| `/memory` | Show memory statistics |
| `/models` | List available models |
| `/history` | Show conversation history |
| `/model <provider> <model>` | Switch LLM model |
| `/export` | Export last research to Markdown |
| `/docs` | List loaded documents |

---

## 🏗 Architecture

```
deep_scout/
├── main.py                 # Entry point + CLI args
├── core/
│   ├── agent.py            # Main orchestrator
│   ├── llm.py              # OpenAI + Ollama providers
│   ├── memory.py           # ChromaDB semantic memory
│   ├── embeddings.py       # Embedding providers
│   ├── rag.py              # Document ingestion + retrieval
│   ├── tools.py            # Tool registry
│   └── config.py           # Settings from .env
├── ui/
│   ├── terminal.py         # Chat loop + command routing
│   ├── streaming.py        # Live token streaming
│   └── panels.py           # Rich UI components
├── tools/
│   ├── web_search.py       # Tavily web search
│   ├── research.py         # Research synthesis + export
│   ├── calculator.py       # Safe math evaluator
│   └── file_reader.py      # File text extraction
├── vectorstore/            # ChromaDB persistent storage
├── conversations/          # JSON conversation history
└── docs/                   # Exported research reports
```

### Key Design Decisions

- **Streaming-first**: All LLM calls use streaming iterators — no blocking waits
- **Provider abstraction**: `LLMProvider` interface makes swapping models trivial
- **Modular tools**: Each tool is a decorated function registered in a central registry
- **Async-ready**: Architecture supports async upgrade without structural changes
- **Fail-safe**: Missing API keys degrade gracefully with clear warnings

---

## ⚙️ Configuration

All settings via `.env`:

```env
LLM_PROVIDER=openai          # openai | ollama
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
EMBEDDING_PROVIDER=openai    # openai | ollama
TAVILY_API_KEY=tvly-...
```

---

## 🗺 Roadmap

- [ ] Autonomous multi-step research agent
- [ ] Web page scraping and full-text indexing
- [ ] Image analysis support (GPT-4V)
- [ ] Voice input/output
- [ ] Plugin system for custom tools
- [ ] REST API mode
- [ ] Multi-user session support
- [ ] Research comparison mode (compare two topics)

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built with ❤️ using Python, Rich, ChromaDB, OpenAI, and Tavily.*
