# Agent server for Google Cloud Run (or any container host).
# It runs the LangGraph server in its single-process, in-memory mode: reviews are
# kept in a SQLite file inside the container and disappear when the container stops.
# The web UI keeps its own copy of each finished review, so readers don't lose them.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY deploy/constraints.txt deploy/constraints.txt
COPY pyproject.toml README.md langgraph.deploy.json ./
COPY research_agent research_agent
RUN pip install -c deploy/constraints.txt . "langgraph-cli[inmem]"

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app

# Cloud Run sets PORT (8080 by default).
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "exec langgraph dev --config langgraph.deploy.json --host 0.0.0.0 --port \"$PORT\" --no-browser --no-reload --n-jobs-per-worker 2"]
