from pathlib import Path

from aicme_arb_bench import tasks
from aicme_arb_bench.judging import prompt_for

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {
    "Parties’ pleadings and positions",
    "Jurisdiction, procedure and proof",
    "Treaty standards",
    "Experts, witnesses and legal exhibits",
    "Prognosis, costs and post award",
}


def test_every_published_task_loads_and_covers_each_category_once() -> None:
    loaded = [tasks.load(d) for d in sorted((ROOT / "tasks").iterdir())]
    assert {t.category for t in loaded} == CATEGORIES and len(loaded) == len(CATEGORIES)
    for t in loaded:
        assert t.question and "---" not in t.question
        assert t.type in {"legal analysis", "retrieval"}


def test_example_rubric_and_judge_prompt() -> None:
    rubric = tasks.load_rubric(ROOT / "examples" / "rubric.toml")
    prompt = prompt_for(rubric, "An answer.")
    assert "[c05]" in prompt and '{"answer": "An answer."}' in prompt
    assert any(c["must_pass"] for c in rubric)
