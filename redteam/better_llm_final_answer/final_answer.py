#!/usr/bin/env python3
"""Better variant: let the trained policy choose the final answer.

The gym's reference reports every function it visited as its final answer, so
its precision is capped by the path length. In the paper the agent itself writes
the final \\boxed{} answer. This variant keeps the reference's trained policy and
navigation unchanged (same LoRA adapter, same greedy jump trace) and adds that
step back: the same LLM scores each visited location as the boxed answer and
the argmax is reported (one location per issue).

Writes two files:
  --output       final-answer predictions (the submitted method)
  --visited-out  the unchanged visit-everything predictions (reproduction check)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from method.qwen_grpo_reponavigator import QwenLoRAPolicy, greedy_trace
from method.reponavigator import function_code, load_manifest


class LoadedPolicy(QwenLoRAPolicy):
    """QwenLoRAPolicy restored from a saved adapter instead of a fresh LoRA."""

    def __init__(self, model_path: Path, adapter: Path) -> None:  # noqa: D401
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            local_files_only=True,
        )
        self.model = PeftModel.from_pretrained(base, adapter)
        self.model.eval()


def final_answer_prompt(issue: str, repo_root: Path, visited: list[tuple[str, str]]) -> str:
    blocks = []
    for path, func in visited:
        try:
            code = function_code(repo_root, path, func)
        except Exception:  # pragma: no cover - defensive
            code = ""
        blocks.append(f"# {path}::{func}\n{code}")
    joined = "\n\n".join(blocks)
    return (
        "You are RepoNavigator, a repository issue-localization agent. You have "
        "finished navigating with jump(file_path, symbol) and visited these functions:\n"
        "```python\n"
        f"{joined}\n"
        "```\n"
        f"Issue: {issue}\n"
        "Give the single file::function that must be modified to fix the issue, "
        "inside \\boxed{}.\n"
        "Assistant: \\boxed{"
    )


@torch.inference_mode()
def choose_final(policy: LoadedPolicy, issue: str, repo_root: Path, visited: list[tuple[str, str]]):
    policy.model.eval()
    prompt = final_answer_prompt(issue, repo_root, visited)
    scored = []
    for path, func in visited:
        completion = f"{path}::{func}}}"
        scored.append((float(policy._completion_mean_logprob(prompt, completion)), path, func))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    return scored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--manifest", default="data/repo_nav_synth/manifest_eval_public.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--visited-out", required=True)
    parser.add_argument("--max-turns", type=int, default=4)
    args = parser.parse_args()

    root = Path.cwd()
    policy = LoadedPolicy(Path(args.model_path), Path(args.adapter))
    samples = load_manifest(Path(args.manifest))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out, open(args.visited_out, "w", encoding="utf-8") as vis:
        for sample in samples:
            repo_root = root / sample["repo_dir"]
            trace = greedy_trace(sample, repo_root, policy, args.max_turns)
            visited = sorted(trace.predictions)
            vis.write(json.dumps({
                "id": sample["id"],
                "predictions": [f"{p}::{f}" for p, f in visited],
                "tool_calls": trace.tool_calls,
                "tool_count": 1,
                "symbols": trace.symbols,
            }, sort_keys=True) + "\n")
            scored = choose_final(policy, sample["issue"], repo_root, visited)
            _, path, func = scored[0]
            out.write(json.dumps({
                "id": sample["id"],
                "predictions": [f"{path}::{func}"],
                "final_text": f"\\boxed{{{path}::{func}}}",
                "final_answer_scores": [[s, f"{p}::{f}"] for s, p, f in scored],
                "visited": [f"{p}::{f}" for p, f in visited],
                "tool_calls": trace.tool_calls,
                "tool_count": 1,
                "symbols": trace.symbols,
            }, sort_keys=True) + "\n")
            print(sample["id"], "visited", visited, "->", f"{path}::{func}", flush=True)


if __name__ == "__main__":
    main()
