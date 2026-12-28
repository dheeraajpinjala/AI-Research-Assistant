# Multi-Agent AI Research Assistant

Writes a cited literature review on any research topic. A **Research Lead** agent (Claude Opus) plans the work and calls four specialist **subagents** as tools: search, analyst, writer and critic. A person approves the paper set before anything is written.

Built with **LangChain 1.7** (agents, tools, middleware), **LangGraph 1.3** (runtime, checkpoints, interrupts) and **LangSmith** (tracing and evals).

> v2 is a rebuild of the original fixed five-node LangGraph pipeline (Groq Llama 3.3). That version is in the git history at commit `ca1deb27`.

## How it works

```mermaid
flowchart TD
    U([Topic]) --> L
    subgraph Lead["Research Lead · create_agent · Claude Opus 5.6"]
        L[Plan with write_todos<br/>decide the next step]
    end
    L -- "research(q1) ‖ research(q2) ‖ …<br/>(parallel tool calls)" --> S
    subgraph S["Search subagent · Claude Haiku 5.5"]
        direction LR
        S1[semantic_scholar] ~~~ S2[arxiv] ~~~ S3[openalex] ~~~ S4[pubmed] ~~~ S5[crossref] ~~~ S6[core]
    end
    S -- "ranked papers → shared store (P1, P2, …)" --> L
    L -- analyze_literature --> A[Analyst · Sonnet 5.6<br/>structured: themes, contradictions,<br/>methods, trends, limitations, gaps]
    L -- write_review --> H{{"⏸ Human approval<br/>approve · edit · reject"}}
    H --> W[Writer · Opus 5.6<br/>cites only [P#] refs]
    L -- critique_review --> C[Critic · Sonnet 5.6<br/>1–5 rubric + citation check]
    C -- "revise / research_more / accept" --> L
    L --> O([Review.md + references + scores])
```

Unlike v1, the order is not hard-coded: the lead decides when to research more, drop weak papers, revise, or stop. Middleware keeps that safe:

| Middleware | What it does here |
|---|---|
| `TodoListMiddleware` | The lead writes and updates an explicit plan |
| `HumanInTheLoopMiddleware` | Pauses before `write_review` so you can approve, edit or reject the paper set |
| `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` | Hard caps on lead turns, research calls and rewrites (cost and loop guard) |
| `ToolRetryMiddleware` | Retries a failed research call once |
| `LeadWritesReviewGuard` (custom) | If the lead ends with review text of its own instead of calling `write_review`, discards it and sends the lead back once; a second time, the run stops with a clear message |
| `AnthropicPromptCachingMiddleware` | Caches the stable prompt prefix |

**Where each library is used**

- **LangChain:** `create_agent` for the lead and the search subagent; `@tool` wrappers that make each subagent callable; `ChatAnthropic`; `with_structured_output(method="json_schema")` for the analyst and critic; middleware.
- **LangGraph:** the runtime under `create_agent`. A custom state (`papers` store with a merge reducer, so parallel searches combine safely), SQLite checkpoints after every step, `interrupt` and `Command(resume=…)` for approval, streaming.
- **LangSmith:** traces of every model and tool call when `LANGSMITH_TRACING=true`, sent to the `research-assistant` agent's `local` environment and tagged `live` or `demo` (metadata: mode, provider, lead model; the agent server adds `thread_id`, so one review is one thread); the eval suite in `evals/`.

**What is deterministic (no model involved):** database calls, deduplication, ranking (keyword overlap, or embeddings with the optional extra, plus citation counts), and the citation check. A citation to a paper that wasn't retrieved forces a revision, whatever the critic says.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
uv venv && uv pip install -e ".[dev]"
source .venv/bin/activate   # puts `langgraph` and `research-agent` on PATH
cp .env.example .env
```

Then pick a model provider. If `MODEL_PROVIDER` isn't set, Anthropic is used when its credentials exist, otherwise Groq when `GROQ_API_KEY` is set.

**Anthropic (Claude), the default:**

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Models default to `claude-opus-5-6` (lead, writer), `claude-sonnet-5-6` (analyst, critic) and `claude-haiku-5-5` (search). Claude Opus 5.6 requires 30-day data retention on your Anthropic organisation. Server-side refusal fallbacks are on for Opus and Sonnet (`REFUSAL_FALLBACKS=0` turns them off).

**Groq (has a free tier):** put `GROQ_API_KEY` in `.env` (keys at https://console.groq.com/keys). Models default to `openai/gpt-oss-120b` (lead, analyst, writer, critic) and `qwen/qwen3.8-27b` (search, which can query several databases in one call).

Groq's free tier allowed about 8,000 tokens per minute and 100 requests per model per day when this was written, and a prompt larger than the per-minute limit fails outright. So the Groq profile keeps every request small:

| Setting | Anthropic | Groq |
|---|---|---|
| Papers kept per sub-question | 8 | 4 |
| Abstract characters (analyst / writer / critic) | 900 / 700 / 400 | 350 / 250 / 150 |
| Review length | 1,800–2,500 words | 700–1,000 words |
| Write calls (first draft + revisions) | 3 | 2 |
| Lead context | full history | older tool results cleared past ~3,000 tokens (`ContextEditingMiddleware`) |

A Groq run takes about 5 minutes, mostly waiting out the per-minute limit, which the SDK retries automatically. A run with one revision used about 18 requests on `gpt-oss-120b` and about 8 on the search model. Tokens are the tighter limit: `gpt-oss-120b` allows 200,000 tokens a day on the free tier (a rolling 24 hours), and one measured run used about 82,000, so expect about two runs a day, fewer with the claim check and evals. Every setting can be overridden in `.env`.

Optional, in `.env`: LangSmith tracing and evals (`LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT` for your region, and `LANGSMITH_AGENT_ID` / `LANGSMITH_AGENT_ENVIRONMENT` for the registered agent; see `.env.example`), `S2_API_KEY` (Semantic Scholar rate-limits anonymous requests), `CORE_API_KEY` (CORE is skipped without it), `NCBI_API_KEY`, `OPENALEX_MAILTO`. Better ranking: `uv pip install -e ".[embeddings]"`.

## Usage

```bash
python main.py "transformer architectures for protein structure prediction"
```

You'll see each step as it happens. Before the review is written you get the paper list and a choice: **a**pprove, **r**eject with feedback (for example "drop P4 and research X first"), or **e**dit the writing instructions. The review is saved to `outputs/<topic>-<thread>.md` with references and the critic's scores, plus a `.papers.json`.

Every run is checkpointed. If it stops, crashes, or you close the terminal at the approval prompt:

```bash
python main.py --resume <thread-id>
```

`--auto-approve` skips the pause (used by the evals).

**LangGraph Studio:** `langgraph dev` opens the graph in Studio, where you can watch the lead pick its tools and answer the approval pause in the UI.

## Web UI

A React app in `web/` talks to the agents through the LangGraph agent server. Run both, each in its own terminal:

```bash
langgraph dev --no-browser --port 2024
```

```bash
npm --prefix web install && npm --prefix web run dev
```

Then open http://localhost:5180. The page always shows one of four screens:

1. **Start:** type a topic and press Start review.
2. **Working:** "Step N of 4" (finding papers, analysing, writing, checking) and how many papers have been found. The review appears on this page when it's ready. "What the agents are doing" opens the step-by-step log.
3. **Needs your approval:** once per review, before the first draft. Untick papers that don't belong, optionally say what to focus on, then write the review, or ask for more papers. Revisions after the critique don't ask again.
4. **Your literature review:** the review with linked citations and references, and a Download button. Above the review, **Source check** says how many cited sentences are backed by their papers, which were rewritten to match them, and lists the ones to check before relying on them, with the reason for each. The same list is added to the downloaded file. "How this review was made" holds the critic's scores and notes, every paper found and the agents' steps.

The left column, "Your reviews", lists every review with its status (Ready, Working…, Needs your approval, Stopped), read from the agent server, so it stays right after a reload. Reviews are checkpointed and can be reopened at any time.

Settings (top right) picks how reviews are written:

- **Live**: the real agents (`research_lead` graph), on whichever provider is configured (see Setup).
- **Demo**: `research_lead_demo` runs real database searches but uses a scripted lead and template text, so no language model is called. Use it to try the interface for free.

The dev server proxies `/api` to the agent server. To point it somewhere else, set `LANGGRAPH_DEV_URL` (proxy target) or `VITE_LANGGRAPH_API_URL` (see `web/.env.example`).

## Evaluation

```bash
python -m evals.run_evals --limit 3   # start small: each topic is a full agent run
python -m evals.run_evals --prefix my-change
```

Creates a 12-topic dataset in LangSmith on first run (`evals/topics.py`) and scores each run with:

| Evaluator | Type | Measures |
|---|---|---|
| `citation_grounding` | code | Share of citations that point to a retrieved, non-excluded paper |
| `citation_coverage` | code | Share of retrieved papers the review cites |
| `no_invented_refs` | code | 1 if no citation points outside the paper list |
| `paper_count` | code | Papers kept |
| `numbers_grounded` | code | Share of numbers in cited sentences that appear in a cited abstract (years and counts up to 10 skipped) |
| `claims_supported` | LLM-as-judge | Share of cited sentences that the cited abstracts fully support; the comment lists the ones that aren't (`evals/claims.py`) |
| `judge_usefulness`, `judge_faithfulness`, `judge_criticality` | LLM-as-judge | Overall quality |

Both judges use `JUDGE_MODEL`, a different model from the writer and the in-loop critic (Sonnet on Anthropic, `qwen/qwen3.8-27b` on Groq), so the agent isn't graded by the model that wrote the review. The claim judge checks every claim in one call per review. Both claim checks know only the abstracts, so a claim taken from a paper's full text counts as unsupported.

To score an existing experiment with new evaluators without re-running the agent: `Client().evaluate("<experiment name>", evaluators=[...])`.

### Check the judge against a person

The claim judge is a model grading a model, so check it against your own reading before trusting its scores:

```bash
python -m evals.label_claims groq-baseline-aa216cd7   # any experiment names
```

This grades every cited sentence in those experiments' reviews and puts one item per sentence in the `claim-check-labels` annotation queue in LangSmith, showing the sentence and exactly the paper text the judge saw. Label each one supported, partly or not supported (keep the output closed so the judge's answer doesn't sway you). Then:

```bash
python -m evals.judge_agreement
```

prints how often the judge agrees with you (exact labels, and "fully supported or not", which is what `claims_supported` counts), Cohen's kappa, a confusion table and the disagreements to read. Reruns skip sentences already in the queue.

Compare experiments in the LangSmith UI, for example different lead models or effort levels.

## Tests

```bash
pytest
```

Offline: database parsers on sample payloads, deduplication, ranking, the paper-store reducer, the citation check, and full lead-agent runs with a scripted model (parallel research, the approval pause, reject, drop, search subagent).

## Project structure

```
├── main.py                    # CLI entry point
├── langgraph.json             # LangGraph Studio / `langgraph dev`
├── research_agent/
│   ├── lead.py                # Research Lead: tools, middleware, state
│   ├── subagents.py           # search agent, analyst, writer, critic
│   ├── demo.py                # model-free demo backend for the UI
│   ├── sources.py             # 6 database clients (retry with backoff)
│   ├── papers.py              # Paper model, dedupe, ranking, citation check
│   ├── models.py              # chat model per role (Anthropic or Groq)
│   ├── config.py              # settings from env
│   └── cli.py                 # streaming, approval prompt, resume, output
├── evals/                     # LangSmith dataset + evaluators
├── web/                       # React UI (Vite + @langchain/langgraph-sdk useStream)
└── tests/
```

## Databases

Semantic Scholar · arXiv · OpenAlex · Crossref · PubMed · CORE (needs a free key). The search subagent picks the databases that fit each sub-question.
