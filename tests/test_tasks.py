from pathlib import Path

from aicme_arb_bench import tasks
from aicme_arb_bench.judging import prompt_for

ROOT = Path(__file__).resolve().parents[1]
AREAS = {
    "Parties’ pleadings and positions",
    "Jurisdiction, procedure and proof",
    "Treaty standards",
    "Experts, witnesses and legal exhibits",
    "Prognosis, costs and post award",
}


def test_every_published_task_loads_and_covers_each_area_once() -> None:
    loaded = [tasks.load(d) for d in sorted((ROOT / "tasks").iterdir())]
    assert {t.area for t in loaded} == AREAS and len(loaded) == len(AREAS)
    for t in loaded:
        assert t.question and "---" not in t.question
        assert t.category in {"legal analysis", "retrieval"}


def test_example_rubric_and_judge_prompt() -> None:
    rubric = tasks.load_rubric(ROOT / "examples" / "rubric.toml")
    prompt = prompt_for(rubric, "An answer.")
    assert "[c05]" in prompt and '{"answer": "An answer."}' in prompt
    assert any(c["must_pass"] for c in rubric)
