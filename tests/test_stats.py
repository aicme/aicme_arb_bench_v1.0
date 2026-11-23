import pytest

from aicme_arb_bench import stats


def test_kappa() -> None:
    assert stats.cohen_kappa([(True, True), (False, False)] * 5) == 1.0
    assert stats.cohen_kappa([(True, False), (False, True)] * 5) == -1.0
    assert stats.cohen_kappa([(True, True)] * 4) is None


def test_bootstrap_over_tasks_is_reproducible_and_brackets_the_mean() -> None:
    runs = [{"task": f"t{i % 6}", "gated": (i % 6) / 5} for i in range(30)]
    point, (low, high) = stats.bootstrap_over_tasks(runs, stats.mean_score(), n=500)
    assert point == pytest.approx(0.5)
    assert low < point < high
    assert stats.bootstrap_over_tasks(runs, stats.mean_score(), n=500) == (point, (low, high))


def test_lean_and_own_lab() -> None:
    answers = [{"verdicts": {"a": {"met": [True, True]}, "b": {"met": [True, False]}, "c": {"met": [False, False]}}}]
    assert stats.lean(answers, "a", ["a", "b", "c"]) == pytest.approx(75.0)
    assert stats.own_lab_lean({"m1": 2.0, "m2": -1.0, "m3": 0.0}, {"m1": "x", "m2": "y", "m3": "y"}, "x") == 2.5


def test_pair_shares() -> None:
    shares = stats.pair_shares({"t1": [True, True], "t2": [True, False], "t3": [False, False, False]})
    assert shares == pytest.approx({"both": 1 / 3, "one": 1 / 3, "neither": 1 / 3})
