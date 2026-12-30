# Multi-Agent AI Research Assistant

Writes a cited literature review on any research topic. A **Research Lead** agent (Claude Opus) plans the work and calls four specialist **subagents** as tools: search, analyst, writer and critic. A person approves the paper set before anything is written.

Built with **LangChain 1.7** (agents, tools, middleware), **LangGraph 1.3** (runtime, checkpoints, interrupts) and **LangSmith** (tracing and evals).

> v2 is a rebuild of the original fixed five-node LangGraph pipeline (Groq Llama 3.3). That version is in the git history at commit `ca1deb27`.

## How it works

```mermaid
flowchart TD
    U([Topic]) --> L
    subgraph Lead["Research Lead · create_agent · Claude Opus 5.6"]
        L[Decide the next step]
    end
    L -- "research([q1, q2, …])<br/>(one call, searches run in parallel)" --> S
    subgraph S["Search subagent · Claude Haiku 5.5"]
        direction LR
        S1[semantic_scholar] ~~~ S2[arxiv] ~~~ S3[openalex] ~~~ S4[pubmed] ~~~ S5[crossref] ~~~ S6[core]
    end
    S -- "ranked papers → shared store (P1, P2, …)" --> L
    L -- analyze_literature --> A[Analyst · Sonnet 5.6<br/>structured: themes, contradictions,<br/>methods, trends, limitations, gaps]
    L -- write_review --> H{{"⏸ Human approval<br/>approve · edit · reject"}}
    H --> W[Writer · Opus 5.6<br/>cites only [P#] refs]
    L -- critique_review --> C[Critic · Sonnet 5.6<br/>1–5 rubric + citation check]
    C -- "revise: one revision + re-score, in the tool" --> W
    C -- "research_more / accept" --> L
    L --> O([Review.md + references + scores])
```

Unlike v1, the order is not hard-coded: the lead decides when to research more, drop weak papers, revise, or stop. Middleware keeps that safe:

| Middleware | What it does here |
|---|---|
| `HumanInTheLoopMiddleware` | Pauses before `write_review` so you can approve, edit or reject the paper set |
| `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` | Hard caps on lead turns, research calls and rewrites (cost and loop guard) |
| `ToolRetryMiddleware` | Retries a failed research call once |
| `LeadWritesReviewGuard` (custom) | If the lead ends with review text of its own instead of calling `write_review`, discards it and sends the lead back once; a second time, the run stops with a clear message |
| `AnthropicPromptCachingMiddleware` | Caches the stable prompt prefix |

Every lead turn resends the whole conversation, so the tools do the routine steps themselves instead of spending lead turns on them. `research` takes all the sub-questions at once and replies with the full paper list and refs. The plan shown in the UI is kept by the tools from what has been done. On a "revise" verdict, `critique_review` runs one revision and scores it again. On Groq this took a run from 15 lead calls (63% of its tokens) to about 6.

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

**Groq (has a free tier):** put `GROQ_API_KEY` in `.env` (keys at https://console.groq.com/keys). Models default to `openai/gpt-oss-120b` (lead, analyst, writer), `openai/gpt-oss-20b` (the claim check) and `qwen/qwen3.8-27b` (search, which can query several databases in one call). Each Groq model has its own daily token limit, so spreading the roles spreads the load.

Groq's free tier allowed about 8,000 tokens per minute and 100 requests per model per day when this was written, and a prompt larger than the per-minute limit fails outright. So the Groq profile keeps every request small:

| Setting | Anthropic | Groq |
|---|---|---|
| Papers kept per sub-question | every relevant one, up to 10 | every relevant one, up to 6 |
| Candidates the relevance check scores | 24 | 16 |
| Abstract characters (analyst / writer / critic) | 900 / 700 / 400 | 350 / 250 / 150 |
| Review length | 1,800–2,500 words | 700–1,000 words |
| Write calls (first draft + revisions) | 3 | 2 |
| Lead context | full history | older tool results cleared past ~3,000 tokens (`ContextEditingMiddleware`) |

**Which papers are kept.** The ranker orders each sub-question's results by keyword match and citations, then a small model (`RELEVANCE_MODEL`, by default the claim check's model) scores the best candidates 0–3 against the review topic. Every paper scoring 2 or 3 is kept, up to the ceiling (`PAPERS_CEILING`), so a well-studied question keeps more papers and a niche one keeps fewer. Below `PAPERS_FLOOR` (3), the best 1s are added and the search says few papers closely match. If the check fails, the search falls back to the fixed `PAPERS_PER_QUESTION`; `RELEVANCE_CHECK=0` turns it off. Demo mode calls no model, so it keeps the fixed cut. The rubric was checked against hand labels: `gpt-oss-120b` agreed with a person on 22 of 30 borderline-weighted papers, and `gpt-oss-20b` agreed with `gpt-oss-120b` on 90% of 422 papers (`python -m evals.retrieval_baseline`, then `python -m evals.label_relevance`).

A Groq run takes about 5 minutes, mostly waiting out the per-minute limit, which the SDK retries automatically. Tokens are the tighter limit: each model allows about 200,000 tokens a day on the free tier (a rolling 24 hours). Every setting can be overridden in `.env`.

### Making the most of Groq's free tier

The measured baseline run used 81,584 tokens, 65,909 of them on `gpt-oss-120b`, so about two runs a day. Since then the lead takes about 6 turns instead of 15, the claim check runs on `gpt-oss-20b`, and evals reuse cached papers. A measured live review used 54,904 tokens, 29,087 of them on `gpt-oss-120b`, with the critic on `gpt-oss-20b`. The critic is back on `gpt-oss-120b` (about 5,000 tokens more per review) because `gpt-oss-20b` scored a review 5.0 out of 5 that the eval judge rated 3 out of 10. `python -m evals.token_report <project or experiment>` prints where a run's tokens went, by step and model (it reads LangSmith and calls no model), so check it after the next live run.

To spend a day's tokens where they tell you the most:

1. **One live review in the web UI** on a topic with known key papers, e.g. "graph neural networks for traffic forecasting". It exercises everything not yet run live: the batched search, the lead guard, the claim check with table rows, the automatic revision and the Source check. Then run `python -m evals.token_report research-assistant-local`.
2. **One paired eval run:** `python -m evals.run_evals --limit 1 --prefix groq-v2 --seed-from groq-baseline-aa216cd7`. The baseline's papers are reused, so the comparison with `groq-baseline-aa216cd7` measures the changes, not search luck, and spends no search tokens.
3. Use anything left for more topics (`--limit 3`), which builds a cache that later experiments reuse.

Work that needs no model (tests, the Demo mode, labelling the judge's queue, token reports) costs nothing, so do it first.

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

1. **Start:** a centred box, like a chat app's: type a topic (or pick one of the example cards) and press the arrow.
2. **Working:** "Step N of 4" (finding papers, analysing, writing, checking) and how many papers have been found. The review appears on this page when it's ready. "What the agents are doing" opens the step-by-step log.
3. **Needs your approval:** once per review, before the first draft. Untick papers that don't belong, optionally say what to focus on, then write the review, or ask for more papers. Revisions after the critique don't ask again.
4. **Your literature review:** the review with linked citations and references, and a Download button. Above the review, **Source check** says how many cited sentences are backed by their papers, which were rewritten to match them, and lists the ones to check before relying on them, with the reason for each. The same list is added to the downloaded file. "How this review was made" holds the critic's scores and notes, every paper found and the agents' steps.

The sidebar, "Your reviews", lists every review with its status (Ready, Working…, Needs your approval, Stopped), read from the agent server, so it stays right after a reload. Reviews are checkpointed and can be reopened at any time; the browser also keeps a copy of each finished review, which is shown if a hosted server has restarted and lost it.

The menu inside the box picks how the review is written:

- **Live**: the real agents (`research_lead` graph), on whichever provider is configured (see Setup).
- **Demo**: `research_lead_demo` runs real database searches but uses a scripted lead and template text, so no language model is called. Use it to try the interface for free.

The dev server proxies `/api` to the agent server. To point it somewhere else, set `LANGGRAPH_DEV_URL` (proxy target) or `VITE_LANGGRAPH_API_URL` (see `web/.env.example`).

## Deploy (free, no card)

A showcase setup: the agent server on **Render**'s free plan and the UI on **Vercel**'s Hobby plan. Neither asks for a card.

- **Render free:** 512 MB and a tenth of a CPU (the server uses about 290 MB). It sleeps after 15 idle minutes and takes about a minute to wake, so the first visit after a quiet spell waits.
- **Reviews live in the server's memory** and are lost when it sleeps or redeploys. The browser keeps a copy of every finished review and shows it when the server no longer has it. A review still in progress is lost if the server stops.
- **A sample review ships inside the UI** (`web/src/samples/`), so visitors can read real output at once, even while the server wakes.
- **The hosted site opens in Demo mode**, which calls no model and is unlimited. Live reviews are capped at `LIVE_REVIEWS_PER_DAY` (5) so the Groq free quota lasts; after that, new Live reviews get a notice. The count resets at midnight UTC and when the server restarts.

**1. Agent server (Render).** Sign in to [Render](https://render.com) with GitHub, choose **New > Blueprint**, and pick this repository. Render reads `render.yaml`, builds the `Dockerfile`, and asks for `GROQ_API_KEY`, `OPENALEX_API_KEY` (free, see Databases; without it OpenAlex finds nothing on Render) and `LANGSMITH_API_KEY` (leave the second empty and set `LANGSMITH_TRACING` to `false` if you don't use LangSmith). The service URL looks like `https://research-assistant-xxxx.onrender.com`.

**2. UI (Vercel).** Sign in to [Vercel](https://vercel.com) with GitHub, import this repository with **Root Directory** set to `web`, and add the environment variable `VITE_LANGGRAPH_API_URL` = the Render URL. Or from a terminal:

```bash
cd web && vercel --prod --build-env VITE_LANGGRAPH_API_URL=https://YOUR-SERVICE.onrender.com
```

**3. Optional: lock the server to the UI.** In Render, set `CORS_ALLOW_ORIGINS` to the Vercel address (for example `https://your-app.vercel.app`) so other sites can't call the server from a browser.

To test the container locally first:

```bash
docker build -t research-assistant . && docker run -p 8080:8080 --env-file .env research-assistant
```

`deploy/constraints.txt` pins the package versions the app was tested with. After upgrading packages, regenerate it with `.venv/bin/python deploy/freeze.py` before deploying.

**Alternative: Google Cloud Run** (faster, no sleep; needs a billing card even within the free tier). `deploy/cloudrun.sh secrets` stores the keys in Secret Manager and `deploy/cloudrun.sh deploy [UI_URL]` builds and deploys one instance; see the comments at the top of the script.

## Evaluation

```bash
python -m evals.run_evals --limit 3   # start small: each topic is a full agent run
python -m evals.run_evals --prefix my-change
python -m evals.run_evals --prefix my-change --seed-from <earlier experiment>   # same papers as that experiment
```

Evals reuse each topic's papers from earlier runs (`research_agent/search_cache.py`, files in `.cache/search/`), so experiments compare the change under test rather than search luck, and skip the search tokens. Pass `--fresh-search` to search again. The web UI always searches fresh.

Creates a 12-topic dataset in LangSmith on first run (`evals/topics.py`) and scores each run with:

| Evaluator | Type | Measures |
|---|---|---|
| `citation_grounding` | code | Share of citations that point to a retrieved, non-excluded paper |
| `citation_coverage` | code | Share of retrieved papers the review cites |
| `no_invented_refs` | code | 1 if no citation points outside the paper list |
| `paper_count` | code | Papers kept |
| `key_papers_found` | code | Share of the topic's landmark papers (`KEY_PAPERS` in `evals/topics.py`, each checked to exist in OpenAlex or arXiv) that the search retrieved; the comment names the missing ones |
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

This grades every cited sentence in those experiments' reviews and puts one item per sentence in the `claim-check-labels` annotation queue in LangSmith, showing the sentence and exactly the paper text the judge saw. Label each one supported, partly or not supported (keep the output closed so the judge's answer doesn't sway you).

Each item also has a `where_to_look` hint, made by code rather than a model: for each cited paper, the abstract sentence that shares the most words with the claim, and which paper (if any) contains each number in it. It speeds up reading but is not an answer: the support can be elsewhere, and shared words don't mean the paper says the same thing. For items recorded before the hint existed, `python -m evals.label_claims --add-hints` queues hinted copies in their place (LangSmith keeps a finished run's inputs as they were). Then:

```bash
python -m evals.judge_agreement
```

prints how often the judge agrees with you (exact labels, and "fully supported or not", which is what `claims_supported` counts), Cohen's kappa, a confusion table and the disagreements to read. Reruns skip sentences already in the queue.

Compare experiments in the LangSmith UI, for example different lead models or effort levels.

## Tests

```bash
pytest
```

Offline: database parsers on sample payloads, deduplication, ranking, the paper-store reducer, the citation check, the claim check, the search cache, the labelling hints, the token report, and full lead-agent runs with a scripted model (batched research, the plan, the approval pause, reject, drop, the automatic revision, the lead guard).

## Project structure

```
├── main.py                    # CLI entry point
├── langgraph.json             # LangGraph Studio / `langgraph dev`
├── langgraph.deploy.json      # the same graphs, for the container (no .env)
├── Dockerfile                 # agent server image for Cloud Run
├── render.yaml                # Render Blueprint (free plan)
├── deploy/                    # cloudrun.sh, pinned package versions
├── research_agent/
│   ├── lead.py                # Research Lead: tools, middleware, state
│   ├── subagents.py           # search agent, analyst, writer, critic
│   ├── demo.py                # model-free demo backend for the UI
│   ├── sources.py             # 6 database clients (retry with backoff)
│   ├── papers.py              # Paper model, dedupe, ranking, citation check
│   ├── grounding.py           # claim check: grade, rewrite or remove unsupported sentences
│   ├── search_cache.py        # optional search cache for repeatable evals
│   ├── models.py              # chat model per role (Anthropic or Groq)
│   ├── config.py              # settings from env
│   └── cli.py                 # streaming, approval prompt, resume, output
├── evals/                     # LangSmith dataset, evaluators, judge labelling, token report
├── web/                       # React UI (Vite + @langchain/langgraph-sdk useStream)
└── tests/
```

## Databases

Semantic Scholar · arXiv · OpenAlex · Crossref · PubMed · CORE (needs a free key). The search subagent picks the databases that fit each sub-question.

OpenAlex needs a free API key (`OPENALEX_API_KEY`, from openalex.org/settings/api) since February 2026. Without one, each IP address gets a tiny daily budget: enough on a home connection, but on a shared host such as Render it is usually used up, and OpenAlex returns nothing.
