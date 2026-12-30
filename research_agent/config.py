"""Settings, all overridable from the environment (or a .env file).

Two model providers are supported:

- anthropic: Claude models (Opus leads and writes, Sonnet analyses and critiques,
  Haiku searches). Needs ANTHROPIC_API_KEY or an `ant auth login` profile.
- groq: open models on Groq (gpt-oss-120b for the main roles, Qwen 3.8 27B for
  search, gpt-oss-20b for the claim check: each Groq model has its own
  daily token limit, so spreading roles spreads the load). Needs GROQ_API_KEY. Groq's free tier allows about 8,000 tokens per
  minute, and a prompt bigger than that fails outright, so this profile uses
  fewer papers, shorter abstracts, a shorter review and one revision at most.
  (The SDK waits out 429s by itself, so runs are slower, not broken.)

MODEL_PROVIDER picks one. If it is unset, Anthropic is used when its credentials
are present, otherwise Groq when GROQ_API_KEY is set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = ("anthropic", "groq")

# Defaults per provider. Every key can still be overridden by its env var.
PROFILES: dict[str, dict[str, str]] = {
    "anthropic": {
        "LEAD_MODEL": "claude-opus-5-6",
        "WRITER_MODEL": "claude-opus-5-6",
        "ANALYST_MODEL": "claude-sonnet-5-6",
        "CRITIC_MODEL": "claude-sonnet-5-6",
        "VERIFIER_MODEL": "claude-sonnet-5-6",  # the claim check
        "SEARCH_MODEL": "claude-haiku-5-5",
        "JUDGE_MODEL": "claude-sonnet-5-6",  # evals only: not the writer's model
        "LEAD_EFFORT": "medium",
        "WRITER_EFFORT": "high",
        "ANALYST_EFFORT": "medium",
        "CRITIC_EFFORT": "medium",
        "SEARCH_EFFORT": "low",
        "JUDGE_EFFORT": "medium",
        "LEAD_MAX_TOKENS": "32000",
        "WRITER_MAX_TOKENS": "64000",
        "ANALYST_MAX_TOKENS": "32000",
        "CRITIC_MAX_TOKENS": "16000",
        "SEARCH_MAX_TOKENS": "8000",
        "JUDGE_MAX_TOKENS": "16000",
        "PAPERS_PER_QUESTION": "8",
        "PAPERS_CEILING": "10",
        "RELEVANCE_CANDIDATES": "24",
        "ANALYST_ABSTRACT_CHARS": "900",
        "WRITER_ABSTRACT_CHARS": "700",
        "CRITIC_ABSTRACT_CHARS": "400",
        "REVIEW_WORDS": "1,800-2,500",
        "LEAD_CONTEXT_TRIGGER": "0",
        "SEARCH_CONCURRENCY": "5",
    },
    "groq": {
        "LEAD_MODEL": "openai/gpt-oss-120b",
        "WRITER_MODEL": "openai/gpt-oss-120b",
        "ANALYST_MODEL": "openai/gpt-oss-120b",
        "CRITIC_MODEL": "openai/gpt-oss-120b",  # gpt-oss-20b scored a review 5.0 that the eval judge rated 3/10
        "VERIFIER_MODEL": "openai/gpt-oss-20b",  # the claim check: its own daily token pool
        "SEARCH_MODEL": "qwen/qwen3.8-27b",  # calls several databases in one turn
        "JUDGE_MODEL": "qwen/qwen3.8-27b",  # evals only: not the writer's model
        "LEAD_EFFORT": "low",
        "WRITER_EFFORT": "low",
        "ANALYST_EFFORT": "low",
        "CRITIC_EFFORT": "low",
        "SEARCH_EFFORT": "low",
        "JUDGE_EFFORT": "low",
        "LEAD_MAX_TOKENS": "1500",
        "WRITER_MAX_TOKENS": "4000",  # 3,000 cut a review off mid-sentence
        "ANALYST_MAX_TOKENS": "2500",
        "CRITIC_MAX_TOKENS": "3000",  # 1,500 cut the rubric off before the verdict
        "SEARCH_MAX_TOKENS": "1000",
        "JUDGE_MAX_TOKENS": "1000",  # qwen's free tier: 1,000 output tokens per minute
        "PAPERS_PER_QUESTION": "4",
        "PAPERS_CEILING": "6",  # more papers would overflow the writer's prompt at 8k tokens a minute
        "RELEVANCE_CANDIDATES": "16",
        "ANALYST_ABSTRACT_CHARS": "350",
        "WRITER_ABSTRACT_CHARS": "250",
        "CRITIC_ABSTRACT_CHARS": "150",
        "REVIEW_WORDS": "700-1,000",
        "MAX_WRITE_CALLS": "2",
        "LEAD_CONTEXT_TRIGGER": "3000",
        "MAX_SEARCH_TOOL_CALLS": "4",
        "SEARCH_CONCURRENCY": "2",  # Qwen's free tier allows about 8,000 tokens a minute
    },
}


def _has_anthropic_credentials() -> bool:
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_PROFILE"):
        return True
    config_home = Path(os.getenv("XDG_CONFIG_HOME", Path.home() / ".config"))
    return (config_home / "anthropic").is_dir()  # written by `ant auth login`


def provider() -> str:
    chosen = os.getenv("MODEL_PROVIDER", "").strip().lower()
    if chosen:
        if chosen not in PROVIDERS:
            raise ValueError(f"MODEL_PROVIDER must be one of {PROVIDERS}, got {chosen!r}")
        return chosen
    if _has_anthropic_credentials():
        return "anthropic"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    return "anthropic"


def _env(name: str, default: str | None = None) -> str:
    """Env var, else the provider profile's default, else `default`."""
    value = os.getenv(name)
    if value is not None:
        return value
    profile_value = PROFILES[provider()].get(name)
    if profile_value is not None:
        return profile_value
    if default is None:
        raise KeyError(name)
    return default


def _int(name: str, default: int | None = None) -> int:
    return int(_env(name, None if default is None else str(default)))


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=provider)

    # Models per role.
    lead_model: str = field(default_factory=lambda: _env("LEAD_MODEL"))
    writer_model: str = field(default_factory=lambda: _env("WRITER_MODEL"))
    analyst_model: str = field(default_factory=lambda: _env("ANALYST_MODEL"))
    critic_model: str = field(default_factory=lambda: _env("CRITIC_MODEL"))
    verifier_model: str = field(default_factory=lambda: _env("VERIFIER_MODEL"))
    search_model: str = field(default_factory=lambda: _env("SEARCH_MODEL"))
    # Grades reviews in evals/. A different model from the writer, so the
    # system isn't scored by the model that wrote the text.
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL"))

    # Effort per role (low | medium | high | xhigh | max). On Groq this becomes
    # gpt-oss's reasoning_effort (xhigh and max map to high).
    lead_effort: str = field(default_factory=lambda: _env("LEAD_EFFORT"))
    writer_effort: str = field(default_factory=lambda: _env("WRITER_EFFORT"))
    analyst_effort: str = field(default_factory=lambda: _env("ANALYST_EFFORT"))
    critic_effort: str = field(default_factory=lambda: _env("CRITIC_EFFORT"))
    search_effort: str = field(default_factory=lambda: _env("SEARCH_EFFORT"))
    judge_effort: str = field(default_factory=lambda: _env("JUDGE_EFFORT"))

    # Output limits per role.
    lead_max_tokens: int = field(default_factory=lambda: _int("LEAD_MAX_TOKENS"))
    writer_max_tokens: int = field(default_factory=lambda: _int("WRITER_MAX_TOKENS"))
    analyst_max_tokens: int = field(default_factory=lambda: _int("ANALYST_MAX_TOKENS"))
    critic_max_tokens: int = field(default_factory=lambda: _int("CRITIC_MAX_TOKENS"))
    search_max_tokens: int = field(default_factory=lambda: _int("SEARCH_MAX_TOKENS"))
    judge_max_tokens: int = field(default_factory=lambda: _int("JUDGE_MAX_TOKENS"))

    # Server-side refusal fallbacks on Claude Opus/Sonnet 5.x (set to "0" to turn off).
    refusal_fallbacks: bool = field(default_factory=lambda: _env("REFUSAL_FALLBACKS", "1") == "1")

    # Cost and loop guards: option B lets the lead decide, so these caps matter.
    max_lead_model_calls: int = field(default_factory=lambda: _int("MAX_LEAD_MODEL_CALLS", 30))
    max_research_calls: int = field(default_factory=lambda: _int("MAX_RESEARCH_CALLS", 8))
    max_write_calls: int = field(default_factory=lambda: _int("MAX_WRITE_CALLS", 3))
    max_search_tool_calls: int = field(default_factory=lambda: _int("MAX_SEARCH_TOOL_CALLS", 6))
    # Search subagents running at once inside one `research` call.
    search_concurrency: int = field(default_factory=lambda: _int("SEARCH_CONCURRENCY", 3))
    # Revisions `critique_review` makes by itself after a "revise" verdict.
    auto_revisions: int = field(default_factory=lambda: _int("AUTO_REVISIONS", 1))
    # Live reviews the server starts per day (UTC), for a public demo on a free model
    # quota. Counted in memory, so a restart resets it. 0 means no cap.
    live_reviews_per_day: int = field(default_factory=lambda: _int("LIVE_REVIEWS_PER_DAY", 0))
    # After each draft, grade every cited sentence against its papers and rewrite
    # or remove the ones that claim more than the papers say (two extra model calls).
    verify_claims: bool = field(default_factory=lambda: _env("VERIFY_CLAIMS", "1") == "1")

    # Retrieval and prompt size.
    # Without the relevance check: how many ranked papers each sub-question keeps.
    papers_per_question: int = field(default_factory=lambda: _int("PAPERS_PER_QUESTION"))
    # The relevance check: a small model scores each sub-question's best candidates
    # 0-3 against the review topic, and every paper scoring 2 or 3 is kept, up to the
    # ceiling. Below the floor, the best 1s are added and the search notes it.
    relevance_check: bool = field(default_factory=lambda: _env("RELEVANCE_CHECK", "1") == "1")
    relevance_model: str = field(default_factory=lambda: _env("RELEVANCE_MODEL", _env("VERIFIER_MODEL")))
    relevance_candidates: int = field(default_factory=lambda: _int("RELEVANCE_CANDIDATES", 24))
    papers_ceiling: int = field(default_factory=lambda: _int("PAPERS_CEILING", 10))
    papers_floor: int = field(default_factory=lambda: _int("PAPERS_FLOOR", 3))
    results_per_source: int = field(default_factory=lambda: _int("RESULTS_PER_SOURCE", 15))
    min_year: int | None = field(default_factory=lambda: int(os.environ["MIN_YEAR"]) if os.getenv("MIN_YEAR") else None)
    analyst_abstract_chars: int = field(default_factory=lambda: _int("ANALYST_ABSTRACT_CHARS"))
    writer_abstract_chars: int = field(default_factory=lambda: _int("WRITER_ABSTRACT_CHARS"))
    critic_abstract_chars: int = field(default_factory=lambda: _int("CRITIC_ABSTRACT_CHARS"))
    review_words: str = field(default_factory=lambda: _env("REVIEW_WORDS"))
    # When the lead's messages pass this many (approximate) tokens, older tool
    # results are replaced with a placeholder in the request. 0 turns it off.
    lead_context_trigger: int = field(default_factory=lambda: _int("LEAD_CONTEXT_TRIGGER"))

    checkpoint_db: str = field(default_factory=lambda: _env("CHECKPOINT_DB", "checkpoints.sqlite"))
    output_dir: str = field(default_factory=lambda: _env("OUTPUT_DIR", "outputs"))


def get_settings() -> Settings:
    return Settings()
