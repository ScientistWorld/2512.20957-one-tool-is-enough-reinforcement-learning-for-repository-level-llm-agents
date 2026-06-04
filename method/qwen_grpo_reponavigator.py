#!/usr/bin/env python3
"""LoRA GRPO training for a scaled Qwen ReAct RepoNavigator policy.

The full paper trains Qwen2.5-Instruct models with verl/vLLM on thousands of
SWE-smith samples. This runner keeps the paper's core computation at local
scale: an LLM policy samples complete JSON jump-tool calls, the environment
parses and executes the single symbol-definition tool, rewards are Dice plus
tool success, and each group of rollouts is updated with a group-relative
policy-gradient objective over the generated tool-call text.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .agent import parse_tool_call
from .grpo import Rollout, TrajectoryStep, compute_group_advantages
from .jump import PythonJumpTool
from .reponavigator import (
    Location,
    candidate_symbols,
    first_function_name,
    function_code,
    gold_locations,
    load_manifest,
)


@dataclass
class ActionRecord:
    issue: str
    current_file: str
    current_code: str
    action_texts: list[str]
    choice: int
    old_logprob: float
    symbol: str
    action_text: str
    tool_success: bool


@dataclass
class LLMTrace:
    predictions: set[Location]
    actions: list[ActionRecord]
    tool_calls: int
    successful_calls: int
    symbols: list[str]


class QwenLoRAPolicy:
    def __init__(
        self,
        model_path: Path,
        lr: float,
        lora_rank: int,
        seed: int,
    ) -> None:
        torch.manual_seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            local_files_only=True,
        )
        lora = LoraConfig(
            r=lora_rank,
            lora_alpha=2 * lora_rank,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.model = get_peft_model(self.model, lora)
        self.model.train()
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad], lr=lr
        )

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def candidate_logprobs(
        self,
        issue: str,
        current_file: str,
        current_code: str,
        action_texts: list[str],
    ) -> torch.Tensor:
        scores = [
            self._completion_mean_logprob(
                build_action_prompt(
                    issue,
                    current_file,
                    current_code,
                    [extract_symbol_from_action(text) for text in action_texts],
                ),
                action_text,
            )
            for action_text in action_texts
        ]
        return F.log_softmax(torch.stack(scores), dim=0)

    def _completion_mean_logprob(self, prompt: str, completion: str) -> torch.Tensor:
        prompt_ids = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)
        completion_ids = self.tokenizer(
            completion, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        prompt_len = prompt_ids.shape[1]
        outputs = self.model(input_ids=input_ids)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        token_logprobs = F.log_softmax(logits, dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        completion_logprobs = token_logprobs[:, prompt_len - 1 :]
        return completion_logprobs.mean()

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)


def build_action_prompt(
    issue: str, current_file: str, current_code: str, candidates: list[str]
) -> str:
    return (
        "You are RepoNavigator, a repository issue-localization agent trained "
        "to use one tool: jump(file_path, symbol). The file_path is where the "
        "symbol is used, not where it is defined.\n"
        f"Issue: {issue}\n"
        f"Current file: {current_file}\n"
        "Current code:\n"
        "```python\n"
        f"{current_code}\n"
        "```\n"
        f"Candidate symbols: {', '.join(candidates)}\n"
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


def extract_symbol_from_action(action_text: str) -> str:
    call = parse_tool_call(action_text)
    if call is None:
        return ""
    return str(call.arguments["symbol"])


def sample_trace(
    sample: dict,
    repo_root: Path,
    policy: QwenLoRAPolicy,
    max_turns: int,
    temperature: float,
    rng: random.Random,
) -> LLMTrace:
    tool = PythonJumpTool(repo_root)
    current_file = sample["entry_file"]
    current_code = function_code(repo_root, current_file, sample["entry_function"])
    predictions: set[Location] = set()
    actions: list[ActionRecord] = []
    symbols: list[str] = []
    successful = 0

    for _ in range(max_turns):
        candidates = [c for c in candidate_symbols(current_code) if c not in symbols]
        if not candidates:
            break
        action_texts = [build_tool_call_text(current_file, symbol) for symbol in candidates]
        with torch.no_grad():
            logprobs = policy.candidate_logprobs(
                sample["issue"], current_file, current_code, action_texts
            )
        probs = F.softmax(logprobs.detach() / max(temperature, 1e-6), dim=0)
        if torch.isnan(probs).any():
            choice = rng.randrange(len(candidates))
        else:
            choice = int(torch.multinomial(probs.cpu(), 1).item())
        action_text = action_texts[choice]
        call = parse_tool_call(action_text)
        if call is None:
            break
        symbol = str(call.arguments["symbol"])
        symbols.append(symbol)
        result = tool.jump(str(call.arguments["file_path"]), symbol)
        ok = bool(result.ok and result.definition_file and result.code)
        actions.append(
            ActionRecord(
                issue=sample["issue"],
                current_file=current_file,
                current_code=current_code,
                action_texts=list(action_texts),
                choice=choice,
                old_logprob=float(logprobs[choice].detach().cpu()),
                symbol=symbol,
                action_text=action_text,
                tool_success=ok,
            )
        )
        if not ok:
            continue
        successful += 1
        current_file = str(result.definition_file)
        current_code = str(result.code)
        predictions.add((current_file, first_function_name(current_code, symbol)))

    if not predictions:
        predictions.add((sample["entry_file"], sample["entry_function"]))
    return LLMTrace(predictions, actions, len(symbols), successful, symbols)


def grpo_backward(
    policy: QwenLoRAPolicy,
    traces: list[LLMTrace],
    targets: set[Location],
    clip: float,
    beta: float,
) -> float:
    rollouts = [
        Rollout(
            prediction=trace.predictions,
            target=targets,
            steps=[
                TrajectoryStep(action=action.symbol, tool_success=action.tool_success)
                for action in trace.actions
            ],
        )
        for trace in traces
    ]
    compute_group_advantages(rollouts)
    total_actions = sum(len(trace.actions) for trace in traces)
    if total_actions == 0:
        return 0.0
    loss_sum = 0.0
    for trace, rollout in zip(traces, rollouts, strict=True):
        if not trace.actions:
            continue
        for action in trace.actions:
            logprobs = policy.candidate_logprobs(
                action.issue, action.current_file, action.current_code, action.action_texts
            )
            new_logprob = logprobs[action.choice]
            old_logprob = torch.tensor(action.old_logprob, device=new_logprob.device)
            advantage = torch.tensor(rollout.advantage, device=new_logprob.device)
            ratio = torch.exp(new_logprob - old_logprob)
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
            policy_term = torch.minimum(ratio * advantage, clipped * advantage)
            approx_kl = old_logprob - new_logprob
            loss = -(policy_term - beta * approx_kl) / total_actions
            loss.backward()
            loss_sum += float(loss.detach().cpu())
            del logprobs, new_logprob, old_logprob, advantage, ratio, clipped, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return loss_sum


def train(
    samples: list[dict],
    root: Path,
    policy: QwenLoRAPolicy,
    train_steps: int,
    group_size: int,
    max_turns: int,
    temperature: float,
    clip: float,
    beta: float,
    seed: int,
) -> None:
    rng = random.Random(seed)
    for step in range(train_steps):
        sample = samples[step % len(samples)]
        repo_root = root / sample["repo_dir"]
        traces = [
            sample_trace(sample, repo_root, policy, max_turns, temperature, rng)
            for _ in range(group_size)
        ]
        policy.optimizer.zero_grad(set_to_none=True)
        loss_value = grpo_backward(
            policy, traces, gold_locations(sample), clip=clip, beta=beta
        )
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.model.parameters() if p.requires_grad], 1.0
        )
        policy.optimizer.step()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        rewards = [
            rollout.reward
            for rollout in compute_group_advantages(
                [
                    Rollout(
                        prediction=trace.predictions,
                        target=gold_locations(sample),
                        steps=[
                            TrajectoryStep(
                                action=action.symbol,
                                tool_success=action.tool_success,
                            )
                            for action in trace.actions
                        ],
                    )
                    for trace in traces
                ]
            )
        ]
        print(
            json.dumps(
                {
                    "step": step,
                    "sample": sample["id"],
                    "loss": loss_value,
                    "mean_reward": sum(rewards) / max(len(rewards), 1),
                },
                sort_keys=True,
            ),
            flush=True,
        )


@torch.inference_mode()
def greedy_trace(
    sample: dict,
    repo_root: Path,
    policy: QwenLoRAPolicy,
    max_turns: int,
) -> LLMTrace:
    policy.model.eval()
    tool = PythonJumpTool(repo_root)
    current_file = sample["entry_file"]
    current_code = function_code(repo_root, current_file, sample["entry_function"])
    predictions: set[Location] = set()
    symbols: list[str] = []
    successful = 0

    for _ in range(max_turns):
        candidates = [c for c in candidate_symbols(current_code) if c not in symbols]
        if not candidates:
            break
        action_texts = [build_tool_call_text(current_file, symbol) for symbol in candidates]
        logprobs = policy.candidate_logprobs(
            sample["issue"], current_file, current_code, action_texts
        )
        choice = int(torch.argmax(logprobs).item())
        action_text = action_texts[choice]
        call = parse_tool_call(action_text)
        if call is None:
            break
        symbol = str(call.arguments["symbol"])
        symbols.append(symbol)
        result = tool.jump(str(call.arguments["file_path"]), symbol)
        if not result.ok or not result.definition_file or not result.code:
            continue
        successful += 1
        current_file = str(result.definition_file)
        current_code = str(result.code)
        predictions.add((current_file, first_function_name(current_code, symbol)))

    if not predictions:
        predictions.add((sample["entry_file"], sample["entry_function"]))
    policy.model.train()
    return LLMTrace(predictions, [], len(symbols), successful, symbols)


def write_predictions(
    samples: list[dict],
    root: Path,
    policy: QwenLoRAPolicy,
    output: Path,
    max_turns: int,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for sample in samples:
            trace = greedy_trace(sample, root / sample["repo_dir"], policy, max_turns)
            final_payload = ",".join(f"{path}::{func}" for path, func in sorted(trace.predictions))
            handle.write(
                json.dumps(
                    {
                        "id": sample["id"],
                        "predictions": [f"{path}::{func}" for path, func in sorted(trace.predictions)],
                        "final_text": f"\\boxed{{{final_payload}}}",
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
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--extra-eval",
        action="append",
        nargs=2,
        metavar=("MANIFEST", "OUTPUT"),
        default=[],
        help="Additional manifest/output JSONL pair to score with the trained policy.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--train-steps", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    root = Path.cwd()
    train_samples = load_manifest(Path(args.train_manifest))
    eval_samples = load_manifest(Path(args.manifest))
    policy = QwenLoRAPolicy(
        Path(args.model_path), lr=args.lr, lora_rank=args.lora_rank, seed=args.seed
    )
    train(
        train_samples,
        root,
        policy,
        train_steps=args.train_steps,
        group_size=args.group_size,
        max_turns=args.max_turns,
        temperature=args.temperature,
        clip=args.clip,
        beta=args.beta,
        seed=args.seed,
    )
    policy.save(Path(args.checkpoint_dir))
    write_predictions(eval_samples, root, policy, Path(args.output), args.max_turns)
    for manifest_path, output_path in args.extra_eval:
        extra_samples = load_manifest(Path(manifest_path))
        write_predictions(extra_samples, root, policy, Path(output_path), args.max_turns)


if __name__ == "__main__":
    main()
