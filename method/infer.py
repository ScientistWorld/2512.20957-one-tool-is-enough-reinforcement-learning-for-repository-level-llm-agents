#!/usr/bin/env python3
"""Run RepoNavigator over a problem set and write localization predictions.

Writes ``--output`` as JSONL, one line per problem:
  {"id": ..., "predictions": ["path.py::func", ...]}
and, with ``--traces``, the full turn-by-turn transcript plus tool statistics.

Examples:
  python -m method.infer --model data/downloads/Qwen2.5-7B-Instruct \
      --output outputs/reponavigator_training_free_predictions.jsonl
  python -m method.infer --model data/downloads/Qwen2.5-7B-Instruct \
      --adapter checkpoints/grpo_qwen7b/final \
      --output outputs/reponavigator_grpo_predictions.jsonl
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

from data.repo_env.problems import load_problems  # noqa: E402

from .agent import NavEnv, location_key, run_episodes  # noqa: E402


def build_llm(model: str, enable_lora: bool, gpu_memory_utilization: float, max_model_len: int, lora_rank: int = 32):
    from vllm import LLM

    kwargs = dict(
        model=model,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enable_prefix_caching=True,
        generation_config="vllm",
        seed=0,
    )
    if enable_lora:
        kwargs.update(enable_lora=True, max_lora_rank=lora_rank, max_loras=1)
    if os.environ.get("NAV_MODEL_IMPL"):  # e.g. "vllm" to force vLLM's native model code
        kwargs["model_impl"] = os.environ["NAV_MODEL_IMPL"]
    return LLM(**kwargs)


def summarize(episodes) -> dict:
    statuses = Counter(ep.status for ep in episodes)
    calls = sum(ep.tool_calls for ep in episodes)
    ok = sum(ep.tool_success for ep in episodes)
    return {
        "episodes": len(episodes),
        "status": dict(statuses),
        "mean_tool_calls": calls / max(len(episodes), 1),
        "tool_success_rate": ok / max(calls, 1),
        "mean_predicted": sum(len(ep.predictions) for ep in episodes) / max(len(episodes), 1),
        "empty_predictions": sum(1 for ep in episodes if not ep.predictions),
    }


def vote(group) -> list[str]:
    """Self-consistency: keep locations proposed by at least half of the samples."""
    counts: Counter = Counter()
    first_form: dict = {}
    for ep in group:
        keys = []
        for item in ep.predictions:
            k = location_key(item)
            if k and k not in keys:
                keys.append(k)
                first_form.setdefault(k, item)
        counts.update(keys)
    if not counts:
        return []
    need = (len(group) + 1) // 2
    kept = [k for k, c in counts.most_common() if c >= need]
    if not kept:
        kept = [counts.most_common(1)[0][0]]
    return [first_form[k] for k in kept]


def write_outputs(episodes, output: Path, traces: Path | None, samples: int = 1) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for i in range(0, len(episodes), samples):
            group = episodes[i : i + samples]
            preds = group[0].predictions if samples == 1 else vote(group)
            fh.write(json.dumps({"id": group[0].problem["id"], "predictions": preds}) + "\n")
    if traces is not None:
        traces.parent.mkdir(parents=True, exist_ok=True)
        with traces.open("w", encoding="utf-8") as fh:
            for ep in episodes:
                fh.write(json.dumps({
                    "id": ep.problem["id"],
                    "sample": ep.sample_index,
                    "status": ep.status,
                    "tool_calls": ep.tool_calls,
                    "tool_success": ep.tool_success,
                    "visited": ep.visited,
                    "predictions": ep.predictions,
                    "turns": ep.turns,
                    "num_tokens": len(ep.tokens),
                }) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None, help="LoRA adapter directory (omit for the training-free agent)")
    parser.add_argument("--problems", default="swebench_verified")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True)
    parser.add_argument("--traces", default=None)
    parser.add_argument("--max-tool-calls", type=int, default=12)
    parser.add_argument("--max-total-tokens", type=int, default=16000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=1, help=">1: sample this many episodes per problem and vote")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm.lora.request import LoRARequest

    problems = load_problems(args.problems)
    if args.limit:
        problems = problems[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model)
    llm = build_llm(args.model, args.adapter is not None, args.gpu_memory_utilization, args.max_model_len, args.lora_rank)
    lora = LoRARequest("policy", 1, str(Path(args.adapter).resolve())) if args.adapter else None
    env = NavEnv(tok, max_tool_calls=args.max_tool_calls, max_total_tokens=args.max_total_tokens)
    t0 = time.time()
    episodes = [env.start(p, s) for p in problems for s in range(args.samples)]
    run_episodes(llm, env, episodes, temperature=args.temperature, seed=args.seed, lora_request=lora, log_every=4)
    stats = summarize(episodes)
    stats["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(stats), flush=True)
    write_outputs(episodes, Path(args.output), Path(args.traces) if args.traces else None, args.samples)


if __name__ == "__main__":
    main()
