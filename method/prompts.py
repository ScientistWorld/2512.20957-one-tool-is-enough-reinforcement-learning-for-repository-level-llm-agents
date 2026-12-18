"""Prompts and tool schema of RepoNavigator (paper Appendix G, verl's default tool template)."""

from __future__ import annotations

JUMP_TOOL = {
    "type": "function",
    "function": {
        "name": "jump",
        "description": (
            "In the specific file path, a symbol is referred and this tool can find where the "
            "symbol is defined. For instance, in the first turn, file_path is the entry point."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "The symbol whose definition code will be given to the agent.",
                },
                "file_path": {
                    "type": "string",
                    "description": "The relevant path to the file where the symbol is referred.",
                },
                "index": {
                    "type": "integer",
                    "description": "Optional. Which occurrence of the symbol in the file to resolve (0-based), "
                    "when the same name refers to different things.",
                },
            },
            "required": ["symbol", "file_path"],
        },
    },
}

MAX_ISSUE_CHARS = 12000

USER_TEMPLATE = """You are given a codebase and an issue, you need to locate the files and functions causing this issue.

You can call the tool to check the definition code of a symbol. You can only check the symbol once for each turn.

The "file_path" is the relevant path of where the symbol is called, NOT where it is defined!

For instance, if "classA.functionB" is what you want to check (which is called in fileA.py), you should directly check "functionB" in "fileA.py".

This is the issue: {issue}

The entry file of the code base is: {entry_file} {entry_function}

Your final answer should be all functions that should be modified, such as: relevant/path/to/file1.py::func_name1,relevant/path/to/file2.py::func_name2, ...(a series of file::function pairs seperated by comma)

Please put your final answer inside \\boxed{{}} only in the last turn. You can only call the tool once each turn.

For instance:
<tool_call>
{{"name": "jump", "arguments": {{"symbol": "symbol_to_be_checked", "file_path": "file_where_the_symbol_is_used"}}}}
</tool_call>"""

TOOL_SUFFIX = "You can check other symbols in previous files, or you can give the final answer."
LIMIT_MESSAGE = "You must not call tools anymore, and you must give the final answer."


def user_prompt(problem: dict) -> str:
    issue = (problem.get("problem_statement") or "").strip()
    if len(issue) > MAX_ISSUE_CHARS:
        issue = issue[:MAX_ISSUE_CHARS] + "\n...(issue truncated)"
    return USER_TEMPLATE.format(
        issue=issue,
        entry_file=problem["entry_file"],
        entry_function=problem["entry_function"],
    )
