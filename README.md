# Multi-Agent AI Research System

Automated literature review generator using LangGraph multi-agent orchestration and academic database search.

## What It Does

Searches 6 academic databases, ranks papers by semantic similarity, and writes a publication-quality literature review with citations. Takes 15 minutes instead of 10 hours.

**Input:** Research topic  
**Output:** 2000-word literature review with 10-15 cited papers

## Architecture

Built with **LangGraph** for stateful multi-agent orchestration with conditional feedback loops:

```
User Query
    │
    ▼
┌──────────────┐
│ Orchestrator │  Decomposes query into 2-3 focused search strategies
└──────┬───────┘
       ▼
┌──────────────┐
│  Researcher  │◄─────────────────────┐
│              │  Searches 6 APIs,     │  (evaluator requests
│              │  ranks by embeddings, │   more papers)
│              │  adaptive filtering   │
└──────┬───────┘                      │
       ▼                              │
┌──────────────┐                      │
│   Analyst    │  6 targeted LLM      │
│              │  analyses: themes,    │
│              │  contradictions,      │
│              │  methodology, trends, │
│              │  limitations, gaps    │
└──────┬───────┘                      │
       ▼                              │
┌──────────────┐                      │
│    Writer    │◄──────────┐          │
│              │  Synthesized review   │
│              │  with citation rules  │  (evaluator requests
└──────┬───────┘           │           │  revision)
       ▼                   │          │
┌──────────────┐           │          │
│  Evaluator   │───────────┤──────────┘
│              │  Quality gate:
│              │  grade < B → revise
│              │  < 5 papers → research more
│              │  else → accept
└──────┬───────┘
       ▼
      END
```

### Key: Conditional Edges (Feedback Loops)

The evaluator uses **LangGraph conditional edges** to route based on quality:

- **Grade ≥ B** → Accept and finish
- **Grade C/F** → Route back to Writer with specific revision feedback
- **< 5 papers** → Route back to Researcher for additional search

This is the core value of LangGraph over a simple sequential pipeline — the system self-corrects based on output quality.

## Technical Decisions

| Component | Choice | Why |
|-----------|--------|-----|
| Orchestration | LangGraph StateGraph | Typed state management + conditional routing for feedback loops |
| Embedding model | all-MiniLM-L6-v2 | Free, local, fast (384-dim sufficient for ranking 100+ papers) |
| LLM | Llama 3.3 70B via Groq | Free tier, fast inference, near-GPT-4 quality for analysis |
| Databases | 6 APIs | No single database has complete coverage |
| Ranking | Semantic similarity + citations | Balances relevance with impact |
| Quality filter | Adaptive thresholds | Works for both broad and niche topics |

## Installation

```bash
pip install -r requirements.txt
```

Create `.env` file:
```
GROQ_API_KEY=your-key-here
```

Get free API key: https://console.groq.com

## Usage

```bash
python main.py "your research topic here"
```

Example:
```bash
python main.py "transformer architectures for protein folding"
```

## Project Structure

```
├── main.py              # Entry point — runs the LangGraph pipeline
├── graph.py             # StateGraph definition with nodes and conditional edges
├── state.py             # TypedDict state shared across all nodes
├── agents/
│   ├── orchestrator.py  # Query decomposition and planning
│   ├── researcher.py    # Multi-database search, semantic ranking, filtering
│   ├── analyst.py       # 6-dimension critical analysis (themes, contradictions, etc.)
│   ├── writer.py        # Synthesized literature review generation
│   └── evaluator.py     # Quality grading and revision routing
├── requirements.txt
└── .env
```

## Databases Searched

- **Semantic Scholar** — Citation data + abstracts
- **arXiv** — Preprints (CS, physics, math, bio)
- **CrossRef** — DOI-linked publications
- **OpenAlex** — 250M+ works, sorted by citations
- **PubMed** — Biomedical literature
- **CORE** — Open access repository
