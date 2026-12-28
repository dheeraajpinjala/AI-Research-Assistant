"""Unit tests never send traces: research_agent.config loads .env, which may turn
LangSmith tracing on, and the fake models in these tests aren't meant for it."""

import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
