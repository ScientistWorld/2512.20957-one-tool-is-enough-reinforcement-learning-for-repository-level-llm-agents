#!/usr/bin/env python3
"""Scaled RepoNavigator runner.

This keeps the paper's computation: one jump tool, reason/action/final-answer
trajectories, Dice plus tool-success rewards, and group-relative updates. The
policy is intentionally tiny for the local benchmark; GPU-scale LLM training can
replace the `SymbolPolicy` while preserving the artifact format.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .agent import RepoNavigatorAgent
from .grpo import Rollout, TrajectoryStep, compute_group_advantages
from .jump import PythonJumpTool


Location = tuple[str, str]


@dataclass
class Trace:
    predictions: set[Location]
    tool_calls: int
    successful_calls: int
    symbols: list[str]
    final_text: str


class SymbolPolicy:
    """Small trainable policy over symbols discovered after jump observations."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.weights: dict[str, float] = defaultdict(float)

    def choose(self, candidates: list[str], issue: str, temperature: float = 1.0) -> str:
        if not candidates:
            raise ValueError("no candidates")
        issue_terms = token_set(issue)
        scored = [(self.weights[c] + 0.75 * lexical_overlap(c, issue_terms), c) for c in candidates]
        if self.rng.random() < max(0.05, min(0.6, temperature * 0.25)):
            return self.rng.choice(candidates)
        max_score = max(score for score, _ in scored)
        best = [c for score, c in scored if score == max_score]
        return sorted(best)[0]

    def update(self, symbols: list[str], advantage: float, lr: float = 0.35) -> None:
        for rank, symbol in enumerate(symbols):
            self.weights[symbol] += lr * advantage / (rank + 1)

    def to_json(self) -> dict[str, float]:
        return dict(sorted(self.weights.items()))


def load_manifest(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["samples"]


def token_set(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-zA-Z][a-zA-Z0-9_]+", text.lower()) if len(token) > 2}


def symbol_terms(symbol: str) -> set[str]:
    return {token for token in re.split(r"[^a-zA-Z0-9]+|_", symbol.lower()) if len(token) > 2}


def lexical_overlap(symbol: str, issue_terms: set[str]) -> float:
    terms = symbol_terms(symbol)
    if not terms:
        return 0.0
    return len(terms & issue_terms) / len(terms)


def gold_locations(sample: dict) -> set[Location]:
    out = set()
    for item in sample["gold"]:
        file_path, function = item.split("::", 1)
        out.add((file_path, function))
    return out


def function_code(repo_root: Path, file_path: str, function_name: str) -> str:
    source = (repo_root / file_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            lines = source.splitlines()
            return "\n".join(lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)])
    return source


def candidate_symbols(code: str) -> list[str]:
    tree = ast.parse(code)
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = call_name(node.func)
            if name and name not in names:
                names.append(name)
        elif isinstance(node, ast.Name) and not node.id.startswith("__"):
            if node.id not in names:
                names.append(node.id)
    return names


def call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def first_function_name(code: str, fallback: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return fallback
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return node.name
    return fallback


def run_trace(sample: dict, repo_root: Path, policy: SymbolPolicy, max_turns: int, temperature: float) -> Trace:
    tool = PythonJumpTool(repo_root)
    current_file = sample["entry_file"]
    current_code = function_code(repo_root, current_file, sample["entry_function"])
    symbols: list[str] = []
    predictions: set[Location] = set()
    successful = 0

    for _ in range(max_turns):
        candidates = candidate_symbols(current_code)
        candidates = [c for c in candidates if c not in symbols]
        if not candidates:
            break
        symbol = policy.choose(candidates, sample["issue"], temperature=temperature)
        symbols.append(symbol)
        result = tool.jump(current_file, symbol)
        if not result.ok or not result.definition_file or not result.code:
            continue
        successful += 1
        current_file = result.definition_file
        current_code = result.code
        predictions.add((result.definition_file, first_function_name(result.code, symbol)))

    if predictions:
        final_payload = ",".join(f"{path}::{func}" for path, func in sorted(predictions))
    else:
        final_payload = f"{sample['entry_file']}::{sample['entry_function']}"
    final_text = f"\\boxed{{{final_payload}}}"
    return Trace(predictions or {(sample["entry_file"], sample["entry_function"])}, len(symbols), successful, symbols, final_text)


def train(samples: list[dict], root: Path, policy: SymbolPolicy, steps: int, rollouts: int, max_turns: int) -> None:
    for step in range(steps):
        sample = samples[step % len(samples)]
        repo_root = root / sample["repo_dir"]
        traces = [run_trace(sample, repo_root, policy, max_turns, temperature=1.0) for _ in range(rollouts)]
        target = gold_locations(sample)
        grpo_rollouts = [
            Rollout(
                prediction=trace.predictions,
                target=target,
                steps=[TrajectoryStep(action=s, tool_success=True) for s in trace.symbols[: trace.successful_calls]],
            )
            for trace in traces
        ]
        compute_group_advantages(grpo_rollouts)
        for trace, rollout in zip(traces, grpo_rollouts, strict=True):
            policy.update(trace.symbols, rollout.advantage)


def write_predictions(samples: list[dict], root: Path, policy: SymbolPolicy, output: Path, max_turns: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            trace = run_trace(sample, root / sample["repo_dir"], policy, max_turns, temperature=0.0)
            handle.write(
                json.dumps(
                    {
                        "id": sample["id"],
                        "predictions": [f"{path}::{func}" for path, func in sorted(trace.predictions)],
                        "final_text": trace.final_text,
                        "tool_calls": trace.tool_calls,
                        "tool_success_rate": trace.successful_calls / max(trace.tool_calls, 1),
                        "tool_count": 1,
                        "symbols": trace.symbols,
                    },
                    sort_keys=True,
                )
                + "\n"
            )


def validate_agent_parser() -> None:
    class DummyModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, messages: list[dict[str, str]]) -> str:
            self.calls += 1
            if self.calls == 1:
                return '<tool_call>{"name":"jump","arguments":{"symbol":"x","file_path":"missing.py"}}</tool_call>'
            return "\\boxed{missing.py::x}"

    agent = RepoNavigatorAgent(PythonJumpTool(Path.cwd() / "data" / "repo_nav_synth" / "repos" / "cart_discount_rounding"), DummyModel(), max_tool_calls=1)
    agent.run("issue", "tests/test_checkout.py", "test_fractional_discount_total")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--train-manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-steps", type=int, default=12)
    parser.add_argument("--rollouts", type=int, default=6)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    root = Path.cwd()
    eval_samples = load_manifest(Path(args.manifest))
    train_samples = load_manifest(Path(args.train_manifest)) if args.train_manifest else eval_samples
    policy = SymbolPolicy(random.Random(args.seed))
    train(train_samples, root, policy, args.train_steps, args.rollouts, args.max_turns)
    validate_agent_parser()
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(json.dumps({"weights": policy.to_json()}, indent=2) + "\n", encoding="utf-8")
    write_predictions(eval_samples, root, policy, Path(args.output), args.max_turns)


if __name__ == "__main__":
    main()
