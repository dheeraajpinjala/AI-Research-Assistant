"""Chat model clients for each role, for either provider (see config.py).

Notes for the Claude 5.6 models (checked against Anthropic's docs, Dec 2026):
- No `temperature` / `top_p` / `top_k`: they return a 400. Depth is set with `effort`.
- Thinking is always on (adaptive); `budget_tokens` and disabled thinking return a 400.
- Forced `tool_choice` returns a 400, so structured output uses
  `method="json_schema"` (native structured outputs) rather than a forced tool call.
- `fallbacks: "default"` re-runs a request the safety classifier declined on an
  earlier model of the same family, inside the same API call.

Notes for Groq (checked Dec 2026):
- gpt-oss-120b supports tool calling and strict `json_schema` structured output.
  Qwen 3.8 27B makes parallel tool calls, which suits the search agent.
- The free tier allows about 100 requests per model per day and 8,000 tokens per minute.
- Structured output can't be combined with streaming, so Groq clients don't stream.
- The SDK retries 429s, waiting for the time the rate-limit headers give.
"""

from __future__ import annotations

from typing import Any

from research_agent.config import Settings, get_settings

_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FALLBACK_FAMILIES = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5")
_GROQ_REASONING = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


def chat_model(model: str, effort: str, *, max_tokens: int = 16_000, streaming: bool = False,
               settings: Settings | None = None, thinking: bool = True) -> Any:
    settings = settings or get_settings()
    if settings.provider == "groq":
        return _groq_model(model, effort, max_tokens, thinking)
    return _anthropic_model(model, effort, max_tokens, streaming, settings)


def _anthropic_model(model: str, effort: str, max_tokens: int, streaming: bool, settings: Settings):
    from langchain_anthropic import ChatAnthropic

    kwargs: dict = {}
    if settings.refusal_fallbacks and model.startswith(_FALLBACK_FAMILIES):
        kwargs["betas"] = [_FALLBACK_BETA]
        kwargs["model_kwargs"] = {"fallbacks": "default"}
    # The API key is read by the SDK from ANTHROPIC_API_KEY (or an `ant auth login`
    # profile). It is never put in graph state, so it never reaches checkpoints or traces.
    return ChatAnthropic(
        model=model,
        effort=effort,
        max_tokens=max_tokens,
        streaming=streaming,
        max_retries=3,
        **kwargs,
    )


GROQ_TPM_LIMIT = 8000  # free tier: one request (prompt + max_tokens) may not exceed this


def fit_max_tokens(prompt_chars: int, max_tokens: int, limit: int = GROQ_TPM_LIMIT) -> int:
    """Groq counts a request's max_tokens toward its per-minute limit and rejects a
    request larger than the limit outright (413). Shrink max_tokens to fit the room
    the prompt leaves; prompt tokens are over-estimated at 3 characters each."""
    room = limit - prompt_chars // 3 - 300
    return max(512, min(max_tokens, room))


def _groq_class():
    from langchain_groq import ChatGroq

    class FittedChatGroq(ChatGroq):
        """ChatGroq whose max_tokens shrinks for long prompts instead of failing."""

        def _fit(self, messages: list, kwargs: dict) -> dict:
            import json
            chars = sum(len(str(m.content)) for m in messages) + len(json.dumps(kwargs.get("tools") or []))
            kwargs["max_tokens"] = fit_max_tokens(chars, kwargs.get("max_tokens") or self.max_tokens or 4000)
            return kwargs

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return super()._generate(messages, stop, run_manager, **self._fit(messages, kwargs))

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            return await super()._agenerate(messages, stop, run_manager, **self._fit(messages, kwargs))

        def _stream(self, messages, stop=None, run_manager=None, **kwargs):
            return super()._stream(messages, stop, run_manager, **self._fit(messages, kwargs))

        def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            return super()._astream(messages, stop, run_manager, **self._fit(messages, kwargs))

    return FittedChatGroq


def _groq_model(model: str, effort: str, max_tokens: int, thinking: bool = True):
    ChatGroq = _groq_class()

    kwargs: dict = {}
    if model.startswith("openai/gpt-oss"):
        kwargs["reasoning_effort"] = _GROQ_REASONING.get(effort, "low")
    elif model.startswith("qwen/") and not thinking:
        # Qwen's thinking counts against Groq's output-tokens-per-minute limit.
        kwargs["reasoning_effort"] = "none"
    # GROQ_API_KEY is read from the environment by the SDK, never from graph state.
    # Free-tier limits are per minute, so allow several retries on 429.
    return ChatGroq(model=model, max_tokens=max_tokens, max_retries=6, **kwargs)


def structured_method(settings: Settings | None = None) -> str:
    """Claude 5.6 rejects forced tool calls, so it needs json_schema; gpt-oss-120b
    on Groq supports json_schema too. Kept as a function so it can differ later."""
    return "json_schema"


def structured(model: Any, schema: Any, settings: Settings | None = None):
    """`model` returning `schema`. On Groq's gpt-oss models the schema is strict
    (constrained decoding, so the reply always parses): without it gpt-oss-20b once
    returned malformed JSON for the critic's rubric and the run failed. A reply that
    still doesn't parse is retried once rather than ending the run."""
    from langchain_core.exceptions import OutputParserException

    s = settings or get_settings()
    name = getattr(model, "model_name", "") or getattr(model, "model", "")
    strict = True if s.provider == "groq" and str(name).startswith("openai/gpt-oss") else None
    runnable = model.with_structured_output(schema, method=structured_method(s), strict=strict) if strict \
        else model.with_structured_output(schema, method=structured_method(s))
    if not hasattr(runnable, "with_retry"):  # test doubles
        return runnable
    retry_on: tuple[type[BaseException], ...] = (OutputParserException,)
    try:  # Groq rejects a reply that doesn't match the schema with a 400 json_validate_failed
        from groq import BadRequestError
        retry_on += (BadRequestError,)
    except ImportError:
        pass
    return runnable.with_retry(retry_if_exception_type=retry_on, stop_after_attempt=2)


def lead_model(settings: Settings | None = None):
    s = settings or get_settings()
    return chat_model(s.lead_model, s.lead_effort, max_tokens=s.lead_max_tokens, streaming=True, settings=s)


def writer_model(settings: Settings | None = None):
    s = settings or get_settings()
    # Long output plus thinking: stream so the request can't hit an HTTP timeout.
    return chat_model(s.writer_model, s.writer_effort, max_tokens=s.writer_max_tokens, streaming=True, settings=s)


def analyst_model(settings: Settings | None = None):
    s = settings or get_settings()
    return chat_model(s.analyst_model, s.analyst_effort, max_tokens=s.analyst_max_tokens, streaming=True, settings=s)


def critic_model(settings: Settings | None = None):
    s = settings or get_settings()
    return chat_model(s.critic_model, s.critic_effort, max_tokens=s.critic_max_tokens, settings=s)


def search_model(settings: Settings | None = None):
    s = settings or get_settings()
    return chat_model(s.search_model, s.search_effort, max_tokens=s.search_max_tokens, settings=s)


def judge_model(settings: Settings | None = None):
    """The eval judge (evals/), kept apart from the in-loop critic and the writer."""
    s = settings or get_settings()
    # Grading a list of claims needs no long reasoning; on Groq's free tier the
    # thinking would also eat the per-minute output allowance.
    return chat_model(s.judge_model, s.judge_effort, max_tokens=s.judge_max_tokens, settings=s, thinking=False)


def verifier_model(settings: Settings | None = None):
    """Grades the writer's cited sentences (research_agent/grounding.py), with room
    for one verdict per sentence. VERIFIER_MODEL, the critic's effort."""
    s = settings or get_settings()
    return chat_model(s.verifier_model, s.critic_effort, max_tokens=max(s.critic_max_tokens, 4000), settings=s)


def fixer_model(settings: Settings | None = None):
    """Rewrites the sentences the verifier flagged: the writer's model, not streamed
    (the output is a short structured list)."""
    s = settings or get_settings()
    return chat_model(s.writer_model, s.writer_effort, max_tokens=s.writer_max_tokens, settings=s)
