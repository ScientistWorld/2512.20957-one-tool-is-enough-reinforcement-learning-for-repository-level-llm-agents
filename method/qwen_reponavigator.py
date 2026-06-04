#!/usr/bin/env python3
"""Qwen-backed ReAct RepoNavigator inference.

This is the scaled LLM policy path for the paper's training-free setting. It
keeps repository access restricted to one tool and scores complete assistant
messages of the paper's form:

    <tool_call>{"name":"jump","arguments":{"file_path":"...","symbol":"..."}}</tool_call>

The candidate set only constrains the tool schema to valid symbols in the
current observation; the model still scores the actual JSON tool-call text that
drives the navigation loop.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .agent import parse_tool_call
from .jump import PythonJumpTool
from .reponavigator import (
    Location,
    Trace,
    candidate_symbols,
    first_function_name,
    function_code,
    load_manifest,
)


class QwenReactPolicy:
    def __init__(self, model_path: Path, device: str = "auto") -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=device,
            local_files_only=True,
        )
        self.model.eval()

    @torch.inference_mode()
    def choose(
        self, issue: str, current_file: str, current_code: str, candidates: list[str]
    ) -> tuple[str, str]:
        if not candidates:
            raise ValueError("no candidates")
        prompt = build_action_prompt(issue, current_file, current_code, candidates)
        actions = [build_tool_call_text(current_file, candidate) for candidate in candidates]
        scores = [
            (self._completion_logprob(prompt, action_text), symbol, action_text)
            for symbol, action_text in zip(candidates, actions, strict=True)
        ]
        _, symbol, action_text = max(scores, key=lambda item: (item[0], item[1]))
        return symbol, action_text

    def _completion_logprob(self, prompt: str, completion: str) -> float:
        prompt_ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        completion_ids = self.tokenizer(completion, return_tensors="pt", add_special_tokens=False).input_ids
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1).to(self.model.device)
        prompt_len = prompt_ids.shape[1]
        logits = self.model(input_ids).logits[:, :-1, :]
        labels = input_ids[:, 1:]
        logprobs = torch.log_softmax(logits, dim=-1)
        token_scores = logprobs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        completion_scores = token_scores[:, prompt_len - 1 :]
        return float(completion_scores.mean().item())


def build_action_prompt(issue: str, current_file: str, current_code: str, candidates: list[str]) -> str:
    candidate_text = ", ".join(candidates)
    return (
        "You are RepoNavigator, a repository issue-localization agent. "
        "You may use exactly one tool type: jump(file_path, symbol), which "
        "opens the definition of a symbol mentioned in the current file.\n"
        f"Issue: {issue}\n"
        f"Current file: {current_file}\n"
        "Current code:\n"
        "```python\n"
        f"{current_code}\n"
        "```\n"
        f"Candidate symbols in the current code: {candidate_text}\n"
        "Return exactly one JSON jump call inside <tool_call></tool_call>. "
        "The file_path argument must be the current file where the symbol is used.\n"
        "Assistant: "
    )


def build_tool_call_text(file_path: str, symbol: str) -> str:
    payload = {
        "name": "jump",
        "arguments": {"file_path": file_path, "symbol": symbol},
    }
    return f"<tool_call>{json.dumps(payload, separators=(',', ':'), sort_keys=True)}</tool_call>"


def run_trace(sample: dict, repo_root: Path, policy: QwenReactPolicy, max_turns: int) -> Trace:
    tool = PythonJumpTool(repo_root)
    current_file = sample["entry_file"]
    current_code = function_code(repo_root, current_file, sample["entry_function"])
    symbols: list[str] = []
    predictions: set[Location] = set()
    successful = 0

    for _ in range(max_turns):
        candidates = [c for c in candidate_symbols(current_code) if c not in symbols]
        if not candidates:
            break
        symbol, action_text = policy.choose(sample["issue"], current_file, current_code, candidates)
        call = parse_tool_call(action_text)
        if call is None:
            break
        symbol = call.arguments["symbol"]
        symbols.append(symbol)
        result = tool.jump(call.arguments["file_path"], symbol)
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
    return Trace(
        predictions or {(sample["entry_file"], sample["entry_function"])},
        len(symbols),
        successful,
        symbols,
        f"\\boxed{{{final_payload}}}",
    )


def write_predictions(
    samples: list[dict],
    root: Path,
    policy: QwenReactPolicy,
    output: Path,
    max_turns: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            trace = run_trace(sample, root / sample["repo_dir"], policy, max_turns)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-turns", type=int, default=4)
    args = parser.parse_args()

    root = Path.cwd()
    samples = load_manifest(Path(args.manifest))
    policy = QwenReactPolicy(Path(args.model_path))
    write_predictions(samples, root, policy, Path(args.output), args.max_turns)


if __name__ == "__main__":
    main()
