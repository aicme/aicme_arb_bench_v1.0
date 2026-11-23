import asyncio
from pathlib import Path
from typing import Any, cast

from model_library.agent import Agent, AgentConfig, AgentHooks, TimeLimit, TurnLimit
from model_library.base import QueryResult, RawResponse, TextInput, ToolCall
from model_library.base.input import SystemInput

from aicme_arb_bench import loop, room
from aicme_arb_bench.tools import tool_set


class ScriptedModel:
    """Stands in for a model: answers each turn with the next scripted tool call, or with plain text."""

    model_name = "scripted"

    def __init__(self, turns: list[tuple[str | None, Any]]) -> None:
        self.turns = iter(turns)
        self.inputs: list[Any] = []

    async def query(self, **kwargs: Any) -> QueryResult:
        history = list(kwargs["input"])
        self.inputs.append(history[-1])
        name, payload = next(self.turns)
        reply = RawResponse(response=payload)
        if name is None:
            return QueryResult(output_text=payload, history=[*history, reply])
        return QueryResult(tool_calls=[ToolCall(id=name, name=name, args=payload)], history=[*history, reply])


def test_the_loop_searches_reads_nudges_and_submits(tmp_path: Path) -> None:
    record = tmp_path / "record" / "2014-06-30_memorial"
    record.mkdir(parents=True)
    (record / "memorial.txt").write_text("Memorial\n\nThe promise utility doctrine changed the law.")
    index = tmp_path / "room.sqlite"
    room.build_index(tmp_path / "record", index, log=lambda _: None)

    model = ScriptedModel(
        [
            ("search_documents", {"query": "promise utility"}),
            (None, "Thinking without a tool call."),
            ("read_document", {"path": "2014-06-30_memorial/memorial.txt"}),
            (
                "submit_final_result",
                {"final_result": "The doctrine changed the law (2014-06-30_memorial/memorial.txt)."},
            ),
        ]
    )
    agent = Agent(
        llm=cast(Any, model),
        tools=tool_set(index),
        name="arb",
        log_dir=tmp_path / "log",
        config=AgentConfig(turn_limit=TurnLimit(max_turns=10), time_limit=TimeLimit(max_seconds=60)),
        hooks=AgentHooks(before_query=loop._before_query, should_stop=loop._never_stop),
    )
    question = TextInput(text=loop.QUESTION_TEMPLATE.format(question="Did the law change?"))
    result = asyncio.run(agent.run([SystemInput(text=loop.SYSTEM_PROMPT), question], question_id="test"))

    assert result.stop_reason == "done_tool"
    assert result.final_answer.startswith("The doctrine changed the law")
    assert "«promise» «utility»" in model.inputs[1].result
    assert isinstance(model.inputs[2], TextInput) and model.inputs[2].text == loop.NUDGE
    assert "characters 0–" in model.inputs[3].result
