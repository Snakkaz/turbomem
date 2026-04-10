# MemPalace — Architecture Analysis & Integration Plan

## What MemPalace Does
- Stores AI conversations **verbatim** in ChromaDB (vector database)
- Organizes memory as a "palace": wings → halls → rooms → closets → drawers
- Achieves 96.6% Recall@5 on LongMemEval (500 questions, zero API calls)
- Runs entirely local — no cloud, no subscription

## Architecture

### Storage Layer
- **ChromaDB** for vector storage + semantic search
- **Raw mode** (default): stores full conversation text, no summarization
- **AAAK mode** (experimental): lossy abbreviation for compression (84.2% — worse than raw)

### Organization (The Palace Metaphor)
- **Wings** = People or projects (e.g., "Stian", "TurboMem project")
- **Halls** = Memory types (conversations, decisions, code, debug sessions)
- **Rooms** = Specific topics within a hall
- **Closets/Drawers** = Fine-grained subcategories

### Retrieval
- Semantic search via ChromaDB embeddings
- Metadata filtering by wing/hall/room narrows search space
- Optional reranking with small LLM (reaches 100% with Haiku rerank)

### MCP Server
- Exposes memory operations as MCP tools
- Any MCP-compatible client (Claude, etc.) can read/write memories
- Tools: `store_memory`, `search_memory`, `list_wings`, `navigate_room`, etc.

## Integration Plan for TurboMem

### Phase 1: MemPalace + Ollama
- MemPalace as memory backend
- Ollama running quantized model (Q4_K_M or better)
- MCP bridge between them
- **Result:** Local AI that remembers everything

### Phase 2: Add TurboQuant Compression
- Replace standard quantization in Ollama/llama.cpp with TurboQuant
- Compress KV-cache with PolarQuant + QJL
- **Result:** Same model quality, less VRAM needed

### Phase 3: Compress MemPalace Itself
- Apply TurboQuant to ChromaDB embeddings
- Smaller vector storage = more memories in less RAM
- **Result:** Unlimited memory on limited hardware

## Key Questions
1. Can we hook TurboQuant into llama.cpp's KV-cache without forking?
2. Does ChromaDB support custom embedding quantization?
3. What's the minimum viable hardware? (Target: 8GB RAM + no GPU)
