from aicme_arb_bench.scoring import combine, panel_scores, scores

RUBRIC = [
    {"criteria": "a", "severity": 3, "must_pass": True},
    {"criteria": "b", "severity": 2, "must_pass": False},
    {"criteria": "c", "severity": 1, "must_pass": False},
]


def test_gated_is_zero_when_a_must_pass_check_fails() -> None:
    s = scores(RUBRIC, [False, True, True])
    assert s["gated"] == 0.0 and s["partial"] == 0.5


def test_gated_equals_partial_when_must_pass_met() -> None:
    s = scores(RUBRIC, [True, True, False])
    assert s["gated"] == s["partial"] == round(5 / 6, 4)


def test_flagged_answer_scores_zero() -> None:
    assert scores(RUBRIC, [True, True, True], flagged=True)["partial"] == 0.0


def test_panel_needs_every_judge() -> None:
    verdicts = [{"met": [True, True, True]}, {"met": [True, False, True]}, {"met": [True, True, True]}]
    assert combine(verdicts)[0] == [True, False, True]
    assert combine(verdicts, need=2)[0] == [True, True, True]
    assert panel_scores(RUBRIC, verdicts)["partial"] == round(4 / 6, 4)


def test_one_flag_flags_the_answer() -> None:
    verdicts = [{"met": [True] * 3}, {"met": [True] * 3, "flagged": True}, {"met": [True] * 3}]
    assert panel_scores(RUBRIC, verdicts)["gated"] == 0.0


def test_no_answer_scores_zero() -> None:
    assert panel_scores(RUBRIC, [])["gated"] == 0.0
