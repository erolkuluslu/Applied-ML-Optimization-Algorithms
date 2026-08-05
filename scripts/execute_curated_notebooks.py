#!/usr/bin/env python3
"""Execute curated notebook code cells in order without requiring nbclient.

This source-level runner is intentionally small. It executes a fresh Python process
per notebook, uses Matplotlib's non-interactive backend, and reports the exact cell
on failure. It validates computation but does not persist notebook outputs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "weekly_implementations").glob("week_*.ipynb"))


def script_for(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    chunks = [
        "import matplotlib",
        "matplotlib.use('Agg')",
        "import matplotlib.pyplot as plt",
        "plt.show = lambda *args, **kwargs: plt.close('all')",
    ]
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            chunks.append(f"\n# --- {path.name} cell {index} ---\n{source}")
    return "\n".join(chunks)


def main() -> None:
    if not NOTEBOOKS:
        raise SystemExit("No curated notebooks found.")
    failures = []
    with tempfile.TemporaryDirectory(prefix="ece567-notebook-run-") as temporary:
        temporary_path = Path(temporary)
        for notebook in NOTEBOOKS:
            script_path = temporary_path / f"{notebook.stem}.py"
            script_path.write_text(script_for(notebook), encoding="utf-8")
            environment = os.environ.copy()
            environment["MPLCONFIGDIR"] = str(temporary_path / "matplotlib")
            print(f"RUN  {notebook.relative_to(ROOT)}", flush=True)
            result = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=ROOT,
                env=environment,
                text=True,
                capture_output=True,
                timeout=300,
            )
            if result.returncode:
                failures.append(notebook.name)
                print(result.stdout)
                print(result.stderr, file=sys.stderr)
            else:
                final_line = result.stdout.strip().splitlines()[-1]
                print(f"PASS {notebook.name}: {final_line}")
    if failures:
        raise SystemExit(f"Execution failed: {', '.join(failures)}")
    print(f"PASS: executed {len(NOTEBOOKS)} curated notebooks top-to-bottom.")


if __name__ == "__main__":
    main()
