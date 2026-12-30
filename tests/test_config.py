"""Provider selection and per-provider defaults."""

import pytest

from research_agent import config, models


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for name in ("MODEL_PROVIDER", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
                 "GROQ_API_KEY", "LEAD_MODEL", "PAPERS_PER_QUESTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))  # no `ant auth login` profile
    return monkeypatch


def test_groq_when_only_groq_key(clean_env):
    clean_env.setenv("GROQ_API_KEY", "test")
    s = config.get_settings()
    assert s.provider == "groq"
    assert s.lead_model == "openai/gpt-oss-120b"
    assert s.papers_per_question == 4


def test_anthropic_preferred_when_both_present(clean_env):
    clean_env.setenv("GROQ_API_KEY", "test")
    clean_env.setenv("ANTHROPIC_API_KEY", "test")
    assert config.get_settings().provider == "anthropic"


def test_explicit_provider_and_overrides(clean_env):
    clean_env.setenv("ANTHROPIC_API_KEY", "test")
    clean_env.setenv("MODEL_PROVIDER", "groq")
    clean_env.setenv("PAPERS_PER_QUESTION", "6")
    s = config.get_settings()
    assert s.provider == "groq" and s.papers_per_question == 6


def test_bad_provider_rejected(clean_env):
    clean_env.setenv("MODEL_PROVIDER", "nope")
    with pytest.raises(ValueError):
        config.get_settings()


def test_groq_client_settings(clean_env):
    clean_env.setenv("GROQ_API_KEY", "test")
    llm = models.lead_model()
    from langchain_groq import ChatGroq
    assert isinstance(llm, ChatGroq)  # FittedChatGroq: max_tokens shrinks for long prompts
    assert llm.model_name == "openai/gpt-oss-120b"
    assert llm.reasoning_effort == "low"


def test_groq_critic_and_claim_check_models(clean_env):
    clean_env.setenv("GROQ_API_KEY", "test")
    assert models.critic_model().model_name == "openai/gpt-oss-120b"
    assert models.verifier_model().model_name == "openai/gpt-oss-20b"
