"""A task is a folder holding instruction.md, the question exactly as the agent receives it, and task.toml."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    category: str
    area: str
    as_of: str
    record_cut: str
    question: str


def load(folder: Path) -> Task:
    meta = tomllib.loads((folder / "task.toml").read_text())["task"]
    return Task(
        id=meta["id"],
        title=meta["title"],
        category=meta["category"],
        area=meta["area"],
        as_of=meta["as_of"],
        record_cut=meta["record_cut"],
        question=(folder / "instruction.md").read_text().strip(),
    )


def load_rubric(path: Path) -> list[dict]:
    """A rubric: [[criterion]] tables with `criteria` (the check), `severity` (1 to 3) and `must_pass`."""
    return tomllib.loads(path.read_text())["criterion"]
