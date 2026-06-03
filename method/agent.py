"""ReAct-style RepoNavigator loop with tool-call and boxed-answer parsing."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .jump import PythonJumpTool

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{(.*?)\}", re.DOTALL)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class AgentStep:
    prompt: str
    model_output: str
    tool_call: ToolCall | None = None
    observation: str | None = None
    tool_success: bool = False


@dataclass
class AgentRun:
    final_text: str
    predictions: set[tuple[str, str]]
    steps: list[AgentStep] = field(default_factory=list)
    stopped_by_limit: bool = False
    invalid_final: bool = False


def parse_tool_call(text: str) -> ToolCall | None:
    match = TOOL_CALL_RE.search(text)
    if not match:
        return None
    payload = json.loads(match.group(1))
    if not isinstance(payload, dict) or payload.get("name") != "jump":
        raise ValueError("tool call must be a JSON object with name='jump'")
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        raise ValueError("tool call arguments must be an object")
    if not isinstance(arguments.get("file_path"), str) or not isinstance(arguments.get("symbol"), str):
        raise ValueError("jump requires string file_path and symbol arguments")
    if "index" in arguments and not isinstance(arguments["index"], int):
        raise ValueError("jump index must be an integer when provided")
    return ToolCall("jump", arguments)


def parse_boxed_predictions(text: str) -> set[tuple[str, str]]:
    matches = BOXED_RE.findall(text)
    if not matches:
        return set()
    raw = matches[-1].strip()
    if not raw:
        return set()
    predictions: set[tuple[str, str]] = set()
    for item in raw.split(","):
        entry = item.strip()
        if not entry or "::" not in entry:
            continue
        file_path, function = entry.split("::", 1)
        file_path = file_path.strip().lstrip("./")
        function = function.strip()
        if file_path and function:
            predictions.add((file_path, function))
    return predictions


def build_system_prompt() -> str:
    return (
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        '<tools>{"type":"function","function":{"name":"jump","description":'
        '"In the specific file path, a symbol is referred and this tool can find '
        'where the symbol is defined.","parameters":{"type":"object","properties":'
        '{"symbol":{"type":"string"},"file_path":{"type":"string"},'
        '"index":{"type":"integer"}},"required":["symbol","file_path"]}}}</tools>\n'
        "For each function call, return a JSON object with function name and "
        "arguments within <tool_call></tool_call> XML tags. Put the final answer "
        "inside \\boxed{} only in the last turn."
    )


def build_user_prompt(issue: str, entry_file: str, entry_point: str | None = None) -> str:
    entry = entry_file if entry_point is None else f"{entry_file} {entry_point}"
    return (
        "You are given a codebase and an issue, you need to locate the files and "
        "functions causing this issue.\n\n"
        "You can call the tool to check the definition code of a symbol. You can "
        "only check the symbol once for each turn. The file_path is where the "
        "symbol is called, not where it is defined.\n\n"
        f"This is the issue: {issue}\n"
        f"The entry file of the code base is: {entry}\n\n"
        "Your final answer should be file::function pairs separated by comma."
    )


class RepoNavigatorAgent:
    """Run the paper's reason-action-observe loop around a model callback."""

    def __init__(
        self,
        jump_tool: PythonJumpTool,
        model: Callable[[list[dict[str, str]]], str],
        max_tool_calls: int = 12,
        max_response_chars: int = 10240,
    ) -> None:
        self.jump_tool = jump_tool
        self.model = model
        self.max_tool_calls = max_tool_calls
        self.max_response_chars = max_response_chars

    def run(self, issue: str, entry_file: str, entry_point: str | None = None) -> AgentRun:
        messages = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": build_user_prompt(issue, entry_file, entry_point)},
        ]
        steps: list[AgentStep] = []
        tool_calls = 0
        stopped_by_limit = False

        while True:
            output = self.model(messages)
            if len(output) > self.max_response_chars:
                steps.append(AgentStep(_history_text(messages), output[: self.max_response_chars]))
                return AgentRun("", set(), steps, stopped_by_limit=True, invalid_final=True)

            step = AgentStep(_history_text(messages), output)
            messages.append({"role": "assistant", "content": output})
            try:
                call = parse_tool_call(output)
            except Exception as exc:
                step.observation = f"<tool_response>Tool call failed: {exc}</tool_response>"
                steps.append(step)
                return AgentRun(output, parse_boxed_predictions(output), steps, invalid_final=True)

            if call is None:
                steps.append(step)
                return AgentRun(output, parse_boxed_predictions(output), steps)

            step.tool_call = call
            tool_calls += 1
            if tool_calls > self.max_tool_calls:
                stopped_by_limit = True
                observation = (
                    "<tool_response>You must not call tools anymore, and you must "
                    "give the final answer.</tool_response>"
                )
                step.observation = observation
                steps.append(step)
                messages.append({"role": "tool", "content": observation})
                output = self.model(messages)
                messages.append({"role": "assistant", "content": output})
                final_step = AgentStep(_history_text(messages), output)
                steps.append(final_step)
                return AgentRun(
                    output,
                    parse_boxed_predictions(output),
                    steps,
                    stopped_by_limit=stopped_by_limit,
                )

            result = self.jump_tool.jump(
                call.arguments["file_path"],
                call.arguments["symbol"],
                int(call.arguments.get("index", 0)),
            )
            step.tool_success = result.ok
            step.observation = f"<tool_response>{result.message}</tool_response>"
            steps.append(step)
            messages.append({"role": "tool", "content": step.observation})


def _history_text(messages: list[dict[str, str]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)
