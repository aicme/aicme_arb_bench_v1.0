"""Command line: build a room's index, run a model on a task, grade an answer with the panel."""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from . import routing, tasks
from .judging import panel
from .loop import GRADEABLE_STOPS, run_task
from .room import build_index
from .scoring import panel_scores


def _index(args: argparse.Namespace) -> None:
    build_index(args.room, args.out)


def _need_key() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set: copy .env.example to .env and add your key, or export it.")


def _run(args: argparse.Namespace) -> None:
    _need_key()
    task = tasks.load(args.task)
    try:
        result = run_task(
            args.model,
            task.question,
            args.index,
            args.out,
            max_time=args.max_time,
            max_turns=args.max_turns or None,
            effort=args.effort,
        )
    except routing.RouteError as e:
        sys.exit(f"route error: {e}")
    stop = result.get("stop_reason")
    print(
        json.dumps(
            {
                "task": task.id,
                "stop_reason": stop,
                "answered": bool(result.get("final_answer")),
                "wall_seconds": result.get("wall_seconds"),
            }
        )
    )
    if stop not in GRADEABLE_STOPS:
        sys.exit(2)


def _grade(args: argparse.Namespace) -> None:
    _need_key()
    rubric = tasks.load_rubric(args.rubric)
    answer = args.answer.read_text() if args.answer.is_file() else ""
    verdicts = panel(rubric, answer) if answer.strip() else []
    print(json.dumps({"scores": panel_scores(rubric, verdicts), "verdicts": verdicts}, indent=1))


def main() -> None:
    load_dotenv(find_dotenv(usecwd=True))
    parser = argparse.ArgumentParser(prog="aicme-arb")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("index", help="build the full-text index of a room folder")
    p.add_argument("room", type=Path)
    p.add_argument("--out", type=Path, default=Path("room.sqlite"))
    p.set_defaults(fn=_index)

    p = sub.add_parser("run", help="run one model on one task")
    p.add_argument("--task", type=Path, required=True, help="a task folder, e.g. tasks/eli-lilly-002")
    p.add_argument("--model", required=True, help="openrouter/<lab>/<model>, or a model-library id")
    p.add_argument("--index", type=Path, required=True, help="the room's index, cut at the task's record date")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-time", type=int, default=90 * 60, help="seconds")
    p.add_argument("--max-turns", type=int, default=100)
    p.add_argument("--effort", default="native", choices=routing.EFFORT_CHOICES)
    p.set_defaults(fn=_run)

    p = sub.add_parser("grade", help="grade an answer against a rubric with the three-judge panel")
    p.add_argument("--rubric", type=Path, required=True)
    p.add_argument("--answer", type=Path, required=True)
    p.set_defaults(fn=_grade)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
