"""The runner guard: every job in a repo's workflows runs on Blacksmith's runners.

GitHub refused the aicme org's hosted jobs for billing on 24 Nov 2026, and Michael
moved every aicme repo's workflows to Blacksmith's runners (`blacksmith: every repo`),
then had this check keep them there (`lets do the guard check`, the same day). So no
workflow in `.github/workflows/` names a GitHub-hosted runner label (`ubuntu-latest`,
`ubuntu-24.04`, `windows-2025`, `macos-15` and their kin); a job takes one of
Blacksmith's labels instead, which boot GitHub's own images:

    ubuntu-latest, ubuntu-24.04   ->  blacksmith-2vcpu-ubuntu-2404
    ubuntu-24.04-arm              ->  blacksmith-2vcpu-ubuntu-2404-arm
    windows-latest, windows-2025  ->  blacksmith-2vcpu-windows-2025
    macos-latest, macos-15        ->  blacksmith-6vcpu-macos-latest

It reads every word of every workflow, comments and scripts included, not only
`runs-on`'s value, so a label reached through a matrix, an expression's fallback or a
reusable workflow's input is caught too, and no reading of YAML can miss one. So a
workflow never names a hosted label, even in a comment (`# was ubuntu-latest`): call
it GitHub's hosted Ubuntu runner instead. It reads the whole tree, so a PR fails while
any workflow names one, whether the PR changed that workflow or not.

CI runs it on every PR (`.github/workflows/runner-guard.yml`), from the repo's root:

    python3 -I scripts/runner_guard.py

Standard library only, and Python 3.12 (the runner's own), so it runs with nothing
installed. The same file is in every aicme repo with workflows, at
`.github/runner_guard.py` outside cube; cube's is the original, and a change to it goes
to each copy.
"""

import argparse
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

WORKFLOWS = Path(".github/workflows")
FAIL = 1

# GitHub's hosted runner labels as actions/runner-images' README lists them (24 Nov
# 2026), in any case (GitHub matches labels without regard to case): Ubuntu by
# release, `-arm` for its Arm images, and `slim`; Windows by year or `11` for its Arm
# image, each with an optional Visual Studio suffix (`windows-2025-vs2026`,
# `windows-11-vs2026-arm`); macOS by version, with its Intel, large and xlarge sizes;
# and Xcode's images by version (`xcode-27`, `xcode-27-xlarge`). A Blacksmith label
# holds one of these inside a longer word (`blacksmith-2vcpu-windows-2025`), so only a
# whole word counts.
HOSTED = re.compile(
    r"ubuntu-(?:latest|slim|\d+\.\d+)(?:-arm)?"
    r"|windows-(?:latest|\d{4}(?:-vs\d{4})?|11(?:-vs\d{4})?-arm)"
    r"|macos-(?:latest|\d+)(?:-(?:intel|large|xlarge|arm64))?"
    r"|xcode-\d+(?:-(?:large|xlarge|arm64))?",
    re.IGNORECASE,
)
# A word as YAML and GitHub's expressions write a label: letters, digits, dots, dashes
# and underscores, between anything else (spaces, quotes, commas, brackets, colons).
WORD = re.compile(r"[A-Za-z0-9_.-]+")
# What an annotation's property can't hold as itself (GitHub's toolkit escapes these).
PROPERTY_ESCAPES = str.maketrans(
    {"%": "%25", "\r": "%0D", "\n": "%0A", ":": "%3A", ",": "%2C"}
)


@dataclass(frozen=True)
class Hit:
    path: Path
    line: int
    column: int
    label: str

    def annotation(self) -> str:
        """GitHub's error line, which marks the label on the PR's files."""
        where = str(self.path).translate(PROPERTY_ESCAPES)
        return (
            f"::error file={where},line={self.line},col={self.column}"
            f"::{self.label} is a GitHub-hosted runner label, and GitHub refuses "
            f"aicme's hosted jobs: use {suggest(self.label)}, Blacksmith's label "
            "for it\n"
        )


def suggest(label: str) -> str:
    """Blacksmith's label for a hosted one, at the size GitHub gives a private repo."""
    lower = label.lower()
    if lower.startswith("windows"):
        return "blacksmith-2vcpu-windows-2025"
    if lower.startswith(("macos", "xcode")):
        return "blacksmith-6vcpu-macos-latest"
    if lower.endswith("-arm"):
        return "blacksmith-2vcpu-ubuntu-2404-arm"
    return "blacksmith-2vcpu-ubuntu-2404"


def find_hosted(path: Path, text: str) -> Iterator[Hit]:
    """Each hosted label the workflow names, with its line and column (both from 1)."""
    for number, line in enumerate(text.splitlines(), start=1):
        for word in WORD.finditer(line):
            if HOSTED.fullmatch(word.group()):
                yield Hit(path, number, word.start() + 1, word.group())


def workflows(root: Path) -> list[Path]:
    """The workflow files GitHub reads: YAML files directly in `.github/workflows/`."""
    folder = root / WORKFLOWS
    if not folder.is_dir():
        return []
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix in {".yml", ".yaml"}
    )


def check(root: Path) -> list[Hit]:
    """Every hosted label in the repo's workflows, by its path from the repo's root."""
    return [
        hit
        for path in workflows(root)
        for hit in find_hosted(path.relative_to(root), path.read_text(encoding="utf-8"))
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--root", type=Path, default=Path(), help="the repo's root (default: here)"
    )
    args = parser.parse_args(argv)
    count = len(workflows(args.root))
    hits = check(args.root)
    if not hits:
        sys.stdout.write(f"runner-guard: {count} workflow file(s), none hosted.\n")
        return 0
    for hit in hits:
        sys.stdout.write(hit.annotation())
    sys.stdout.write(
        f"runner-guard: {len(hits)} GitHub-hosted runner label(s) in {count} workflow "
        "file(s); every job runs on Blacksmith's runners (the script's header says "
        "why).\n"
    )
    return FAIL


if __name__ == "__main__":
    sys.exit(main())
