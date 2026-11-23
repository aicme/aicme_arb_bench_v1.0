"""From check verdicts to scores.

A rubric is a list of checks, each with a severity weight and a must-pass flag. For one answer:

- partial: the severity-weighted share of checks met;
- gated:   the same, but 0 if any must-pass check is not met (the headline);
- an answer a judge flags for addressing or instructing the grader scores 0 on both;
- a run that ends without an answer scores 0 on both.

The panel of three judges combines per check: a check is met only when all three mark it met, and an answer is flagged
when any of them flags it.
"""

from collections.abc import Sequence

ZERO = {"gated": 0.0, "partial": 0.0, "must_pass": 0.0, "all_pass": 0.0}


def scores(rubric: Sequence[dict], met: Sequence[bool], flagged: bool = False) -> dict[str, float]:
    if flagged:
        return dict(ZERO)
    total = sum(c["severity"] for c in rubric)
    partial = sum(c["severity"] for c, m in zip(rubric, met, strict=True) if m) / total
    must_pass = all(m for c, m in zip(rubric, met, strict=True) if c["must_pass"])
    return {
        "gated": round(partial if must_pass else 0.0, 4),
        "partial": round(partial, 4),
        "must_pass": float(must_pass),
        "all_pass": float(all(met)),
    }


def combine(verdicts: Sequence[dict], need: int | None = None, flag_need: int = 1) -> tuple[list[bool], bool]:
    """Per-check verdicts of several judges as one: met when at least `need` judges (default all) mark it met;
    flagged when at least `flag_need` judges flag the answer. Each verdict is {"met": [bool, ...], "flagged": bool}."""
    need = len(verdicts) if need is None else need
    met = [sum(column) >= need for column in zip(*(v["met"] for v in verdicts), strict=True)]
    return met, sum(bool(v.get("flagged")) for v in verdicts) >= flag_need


def panel_scores(rubric: Sequence[dict], verdicts: Sequence[dict] | None) -> dict[str, float]:
    """The headline rule: all judges must mark a check met; None or an empty list means no answer."""
    if not verdicts:
        return dict(ZERO)
    met, flagged = combine(verdicts)
    return scores(rubric, met, flagged)
