"""The agent loop every model runs in: model-library's Agent with the room's five tools.

The loop sends the system prompt and the task's question, then alternates model calls and tool calls until the model
calls submit_final_result or reaches its time or turn limit. It never stops on a turn without a tool call: it asks the
model to continue. When the context window overflows, the oldest turns are dropped. The submitted answer is written
to a file for grading, and result.json records how the run ended, the route and the versions.
"""

import asyncio
import json
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from model_library.agent import (
    Agent,
    AgentConfig,
    AgentHooks,
    TimeLimit,
    TurnLimit,
    TurnResult,
    default_before_query,
    truncate_oldest,
)
from model_library.base import LLMConfig, RawResponse, TextInput
from model_library.base.input import InputItem, SystemInput
from model_library.exceptions import MaxContextWindowExceededError
from model_library.registry_utils import get_registry_model

from . import routing
from .tools import tool_set

SYSTEM_PROMPT = """You are a financial agent. You are given a question and you need to answer it using the tools provided.
You will not be able to interact with the user or ask clarifications, you must answer the question only based on the information provided.

Your only source is the data room for this question; there is no internet access. Find documents with list_documents and search_documents, and read them with read_document.

When you have the final answer, you should call the `submit_final_result` tool with it. Your submission will not be processed unless you call this tool.

You should include any necessary step-by-step reasoning, justification, calculations, or explanation in your answer. You will be evaluated both on the accuracy of the final answer, and the correctness of the supporting logic.

When possible, please provide any calculated answers to at least two decimal places (e.g. 18.78% rather than 19%). Please do not round intermediate steps in any calculations - you should only round your final answer.

If documents in the data room disagree, say which one you rely on and why. At the end of your answer, list the documents you relied on (their paths)."""
QUESTION_TEMPLATE = "Question:\n{question}"
NUDGE = (
    "Your last response produced no tool call. Call `submit_final_result` if you have a final result, otherwise "
    "continue with the next tool call."
)

MAX_TIME_SECONDS = 90 * 60
MAX_TURNS = 100
WATCHDOG_GRACE_SECONDS = 10 * 60
GRADEABLE_STOPS = {"done_tool", "max_time", "max_turns", "should_stop"}


def _before_query(history: list[InputItem], last_error: Exception | None) -> list[InputItem]:
    if isinstance(last_error, MaxContextWindowExceededError):
        return truncate_oldest(history)
    if history and isinstance(history[-1], RawResponse):
        history.append(TextInput(text=NUDGE))
    return default_before_query(history, last_error)


def _never_stop(turn_result: TurnResult) -> bool:
    return False


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def build_llm(model: str, effort: str) -> tuple[Any, routing.Route | None]:
    """An OpenRouter route for openrouter/<lab>/<model>; any other id is a model-library id on the lab's own key."""
    config = LLMConfig()
    if routing.is_openrouter(model):
        route = routing.resolve_route(model, effort, registry=routing.native_registry())
        return routing.create_llm(route, config), route
    return get_registry_model(model, config), None


async def run(
    model: str,
    question: str,
    index: Path,
    log_dir: Path,
    *,
    max_time: int = MAX_TIME_SECONDS,
    max_turns: int | None = MAX_TURNS,
    effort: str = "native",
) -> dict:
    llm, route = build_llm(model, effort)
    agent = Agent(
        llm=llm,
        tools=tool_set(index),
        name="arb",
        log_dir=log_dir,
        config=AgentConfig(
            turn_limit=TurnLimit(max_turns=max_turns) if max_turns else None, time_limit=TimeLimit(max_seconds=max_time)
        ),
        hooks=AgentHooks(before_query=_before_query, should_stop=_never_stop),
    )
    started = time.time()
    try:
        result = await asyncio.wait_for(
            agent.run(
                [SystemInput(text=SYSTEM_PROMPT), TextInput(text=QUESTION_TEMPLATE.format(question=question))],
                question_id="arb",
                atif_export=True,
            ),
            timeout=max_time + WATCHDOG_GRACE_SECONDS,
        )
        out = result.model_dump(mode="json")
    except TimeoutError:
        out = {
            "stop_reason": "watchdog",
            "final_answer": None,
            "final_error": {"type": "Watchdog", "message": "no result after the time limit and its grace period"},
        }
    out["wall_seconds"] = round(time.time() - started, 1)
    out["route"] = route.record() if route else {"via": "native", "model": model}
    out["harness"] = {
        "model_library": _version("model-library"),
        "aicme_arb_bench": _version("aicme-arb-bench"),
        "max_time_seconds": max_time,
        "max_turns": max_turns,
    }
    return out


def run_task(model: str, question: str, index: Path, out_dir: Path, **limits: Any) -> dict:
    """Runs one attempt and writes answer.md (when the model answered) and result.json to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(run(model, question, index, out_dir / "log", **limits))
    if answer := result.get("final_answer"):
        (out_dir / "answer.md").write_text(answer + "\n")
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result
