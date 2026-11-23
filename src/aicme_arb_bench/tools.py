"""The five tools the agent has: list, search and read the room, a calculator, and submit its answer."""

import logging
import math
from contextlib import closing
from pathlib import Path
from typing import Any

from model_library.agent import Tool, ToolOutput
from simpleeval import SimpleEval

from . import room

SUBMIT_DESCRIPTION = (
    "Submits the final answer to the user. You should include your final answer, as well as any necessary reasoning, "
    "justification, calculations, and explanation. Finally, you should provide any sources used to answer the question. "
    "You MUST use this tool to submit your final result. The user will not see your response if you do not use this tool "
    "to submit. You will not be able to continue working after this tool is called; the conversation will be ended."
)
CALCULATOR_DESCRIPTION = (
    "Evaluate a mathematical expression and return the result. Use this tool for all arithmetic calculations instead of "
    "computing by hand. Supports: +, -, *, /, ** (exponentiation), % (modulo), and parentheses for grouping. Available "
    "functions: abs(), min(), max(), sqrt(), log(), log10(). Examples: '(5000 - 3200) * 0.21', "
    "'(2865507 / 1905871) ** 0.5 - 1', '14060 / 2148'."
)


def _int(value: Any, default: int) -> int:
    try:
        return int(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


class RoomTool:
    """Reads the room's index; lookup failures come back to the model as tool errors."""

    def __init__(self, index: Path) -> None:
        super().__init__()
        self.index = index

    def call(self, fn, *args) -> ToolOutput:
        try:
            with closing(room.connect(self.index)) as db:
                return ToolOutput(output=fn(db, *args))
        except (room.NotFound, ValueError) as e:
            return ToolOutput(output=f"Error: {e}", error=str(e))


class ListDocuments(RoomTool, Tool):
    name = "list_documents"
    description = room.DESCRIPTIONS["list_documents"]
    parameters: dict[str, Any] = {"prefix": {"type": "string", "description": "Optional folder prefix to list"}}
    required: list[str] = []

    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        return self.call(room.list_documents, args.get("prefix") or None)


class SearchDocuments(RoomTool, Tool):
    name = "search_documents"
    description = room.DESCRIPTIONS["search_documents"]
    parameters: dict[str, Any] = {
        "query": {"type": "string", "description": "Words, phrase or regular expression to find"},
        "path": {"type": "string", "description": "Optional: search only this document (path as listed)"},
        "regex": {"type": "boolean", "description": "Treat query as a regular expression (default false)"},
        "max_results": {"type": "integer", "description": "Maximum matches to return (default 20, at most 100)"},
    }
    required: list[str] = ["query"]

    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        return self.call(
            room.search_documents,
            str(args.get("query", "")),
            args.get("path") or None,
            bool(args.get("regex", False)),
            _int(args.get("max_results"), 20),
        )


class ReadDocument(RoomTool, Tool):
    name = "read_document"
    description = room.DESCRIPTIONS["read_document"]
    parameters: dict[str, Any] = {
        "path": {"type": "string", "description": "Document path exactly as list_documents shows it"},
        "offset": {"type": "integer", "description": "Character offset to start from (default 0)"},
        "max_chars": {"type": "integer", "description": f"Characters to return (default {room.DEFAULT_READ_CHARS})"},
    }
    required: list[str] = ["path"]

    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        return self.call(
            room.read_document,
            str(args.get("path", "")),
            _int(args.get("offset"), 0),
            _int(args.get("max_chars"), room.DEFAULT_READ_CHARS),
        )


class Calculator(Tool):
    name = "calculator"
    description = CALCULATOR_DESCRIPTION
    parameters: dict[str, Any] = {
        "expression": {"type": "string", "description": "The mathematical expression to evaluate"}
    }
    required: list[str] = ["expression"]

    def __init__(self) -> None:
        super().__init__()
        self._evaluator = SimpleEval(
            functions={"abs": abs, "min": min, "max": max, "sqrt": math.sqrt, "log": math.log, "log10": math.log10}
        )

    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        expression = args.get("expression", "")
        if not expression:
            return ToolOutput(output="Error: expression must not be empty", error="empty expression")
        try:
            return ToolOutput(output=str(self._evaluator.eval(expression)))
        except ZeroDivisionError:
            message = f"Error: division by zero in '{expression}'"
        except OverflowError:
            message = f"Error: numerical overflow in '{expression}'"
        except Exception:
            message = f"Error: invalid expression '{expression}'"
        logger.warning(message)
        return ToolOutput(output=message, error=message)


class SubmitFinalResult(Tool):
    name = "submit_final_result"
    description = SUBMIT_DESCRIPTION
    parameters: dict[str, Any] = {
        "final_result": {"type": "string", "description": "The final result to submit to the user"}
    }
    required: list[str] = ["final_result"]

    async def execute(self, args: dict[str, Any], state: dict[str, Any], logger: logging.Logger) -> ToolOutput:
        final_result = args.get("final_result")
        if not final_result:
            message = "Final result must not be empty"
            logger.error(f"Submission failed: {message}")
            return ToolOutput(output=message, error=message, done=False)
        return ToolOutput(output=final_result, done=True)


def tool_set(index: Path) -> list[Tool]:
    return [ListDocuments(index), SearchDocuments(index), ReadDocument(index), Calculator(), SubmitFinalResult()]
