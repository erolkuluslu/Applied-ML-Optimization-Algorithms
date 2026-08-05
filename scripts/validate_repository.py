#!/usr/bin/env python3
"""Static repository checks for the curated ECE 567 guide."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CURATED = sorted((ROOT / "weekly_implementations").glob("week_*.ipynb"))
EXPECTED = {f"week_{week:02d}" for week in range(5, 10)}


def main() -> None:
    failures = []
    stems = {"_".join(path.stem.split("_")[:2]) for path in CURATED}
    if stems != EXPECTED:
        failures.append(f"curated notebook set: expected {EXPECTED}, got {stems}")

    for path in CURATED:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"{path}: invalid JSON: {exc}")
            continue
        if document.get("nbformat") != 4:
            failures.append(f"{path}: expected nbformat 4")
        cells = document.get("cells", [])
        markdown_text = "\n".join(
            "".join(cell.get("source", []))
            for cell in cells if cell.get("cell_type") == "markdown"
        )
        for heading in ["# Week", "## Goal", "## Setup", "## Checks", "## Exercises"]:
            if heading not in markdown_text:
                failures.append(f"{path}: missing {heading!r}")
        for number, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            try:
                ast.parse(source, filename=f"{path.name}:cell-{number}")
            except SyntaxError as exc:
                failures.append(f"{path}: code cell {number}: {exc}")

    review_files = sorted((ROOT / "literature_reviews").glob("week_*.md"))
    if len(review_files) != 9:
        failures.append(f"expected 9 weekly literature reviews, found {len(review_files)}")
    for path in review_files:
        text = path.read_text(encoding="utf-8")
        if "## Curated reading set" not in text or "## Critical reading lens" not in text:
            failures.append(f"{path}: missing required review sections")

    required = [
        ROOT / "README.md",
        ROOT / "docs/course_map.md",
        ROOT / "docs/repository_curation_notes.md",
        ROOT / "weekly_implementations/README.md",
        ROOT / "instructor_materials/README.md",
        ROOT / "literature_reviews/README.md",
        ROOT / "final_project/README.md",
        ROOT / "homeworks/README.md",
    ]
    for path in required:
        if not path.is_file():
            failures.append(f"missing {path.relative_to(ROOT)}")

    if failures:
        print("\n".join(f"FAIL: {failure}" for failure in failures))
        raise SystemExit(1)
    print(
        f"PASS: {len(CURATED)} curated notebooks, "
        f"{len(review_files)} weekly reviews, and repository indexes validated."
    )


if __name__ == "__main__":
    main()
