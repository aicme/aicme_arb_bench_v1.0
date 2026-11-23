"""The statistics reported with the results.

- Model scores are means over a model's scored runs. Intervals are 95% percentile intervals from a bootstrap over
  tasks: tasks are resampled with replacement and carry all their runs, so the interval reflects which tasks were set.
- Agreement between two judges is Cohen's kappa over the checks both graded.
- A judge's lean toward a model is its met rate on that model's checks minus the mean met rate of the other two panel
  judges on the same checks, in points. Its own-lab lean is its mean lean on its own lab's models minus its mean lean
  on other labs' models, which removes the judge's general strictness.
- Two-run consistency: for a random pair of a model's runs on one task, how often both pass, one passes or neither.
"""

import random
import statistics as st
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import combinations

BOOTSTRAP = 2000
SEED = 3


def percentile_interval(samples: Sequence[float]) -> tuple[float, float]:
    xs = sorted(samples)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def bootstrap_over_tasks(
    runs: Sequence[dict], statistic: Callable[[Sequence[dict]], float | None], n: int = BOOTSTRAP, seed: int = SEED
) -> tuple[float, tuple[float, float]]:
    """`runs` are dicts with a "task" key; `statistic` maps a list of runs to a number. Returns the point estimate
    and its 95% interval."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_task[r["task"]].append(r)
    tasks = sorted(by_task)
    rng = random.Random(seed)
    draws = []
    for _ in range(n):
        sample = [r for t in (rng.choice(tasks) for _ in tasks) for r in by_task[t]]
        if (value := statistic(sample)) is not None:
            draws.append(value)
    point = statistic(list(runs))
    if point is None:
        raise ValueError("the statistic is undefined on these runs")
    return point, percentile_interval(draws)


def mean_score(key: str = "gated") -> Callable[[Sequence[dict]], float | None]:
    return lambda runs: st.mean(r[key] for r in runs) if runs else None


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def lean(answers: Sequence[dict], judge: str, judges: Sequence[str]) -> float | None:
    """Points by which `judge` marks checks met more often than the mean of the other judges, over `answers`
    (each {"verdicts": {judge: {"met": [...]}}}) graded by every judge."""
    own = others = checks = 0.0
    for a in answers:
        v = a["verdicts"]
        if not all(j in v for j in judges):
            continue
        own += sum(v[judge]["met"])
        others += st.mean(sum(v[o]["met"]) for o in judges if o != judge)
        checks += len(v[judge]["met"])
    return 100 * (own - others) / checks if checks else None


def own_lab_lean(leans: dict[str, float], lab_of: dict[str, str], judge_lab: str) -> float | None:
    """A judge's mean lean on its own lab's models minus its mean lean on every other lab's models."""
    own = [x for m, x in leans.items() if lab_of[m] == judge_lab]
    rest = [x for m, x in leans.items() if lab_of[m] != judge_lab]
    return st.mean(own) - st.mean(rest) if own and rest else None


def pair_shares(passes_by_task: dict[str, Sequence[bool]]) -> dict[str, float] | None:
    """For a random pair of distinct runs on the same task, averaged over tasks: the share where both pass, exactly
    one passes, or neither passes. Tasks with fewer than two runs are skipped."""
    shares = []
    for passes in passes_by_task.values():
        pairs = list(combinations(passes, 2))
        if pairs:
            shares.append(
                (
                    sum(a and b for a, b in pairs) / len(pairs),
                    sum(a != b for a, b in pairs) / len(pairs),
                    sum(not a and not b for a, b in pairs) / len(pairs),
                )
            )
    if not shares:
        return None
    both, one, neither = (st.mean(s[i] for s in shares) for i in range(3))
    return {"both": both, "one": one, "neither": neither}
