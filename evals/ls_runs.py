"""Read runs with LangSmith's runs.query API (list_runs is removed after Feb 15, 2027).

runs.query is async and returns only the fields named in `selects`, so this wraps
it for the scripts here: one synchronous call, every page, the fields they use.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

from langsmith import Client

FIELDS = ["ID", "NAME", "START_TIME", "INPUTS", "OUTPUTS", "METADATA", "EXTRA"]
# The query API accepts at most about 400 days of start times per request.
WINDOW = timedelta(days=400)


def root_runs(client: Client, project_name: str, fields: list[str] | None = None) -> list[Any]:
    """Every root run of a project started in the last ~400 days."""
    project_id = str(client.read_project(project_name=project_name).id)

    async def fetch() -> list[Any]:
        out = []
        async for run in client.runs.query(project_ids=[project_id], is_root=True, selects=fields or FIELDS,
                                           min_start_time=datetime.now(timezone.utc) - WINDOW, page_size=100):
            out.append(run)
        return out

    return asyncio.run(fetch())


def metadata(run: Any) -> dict[str, Any]:
    """A run's metadata, whichever API returned it."""
    return getattr(run, "metadata", None) or (getattr(run, "extra", None) or {}).get("metadata") or {}
