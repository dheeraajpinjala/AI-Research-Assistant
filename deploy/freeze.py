"""Write deploy/constraints.txt from the packages installed in this environment.

    .venv/bin/python deploy/freeze.py
"""

import importlib.metadata as metadata
from pathlib import Path

SKIP = {"multi-agent-research-assistant", "pip", "setuptools", "wheel", "pytest", "pluggy", "iniconfig"}

versions = {}
for dist in metadata.distributions():
    name = (dist.metadata["Name"] or "").lower()
    if name and name not in SKIP:
        versions[name] = dist.version

lines = [
    "# Exact versions from the dev environment that the app was tested with.",
    "# Regenerate after upgrading packages: .venv/bin/python deploy/freeze.py",
    *(f"{name}=={versions[name]}" for name in sorted(versions)),
]
out = Path(__file__).with_name("constraints.txt")
out.write_text("\n".join(lines) + "\n")
print(f"Wrote {len(versions)} pins to {out}")
