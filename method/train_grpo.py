#!/usr/bin/env python3
"""GRPO training of RepoNavigator (paper Sec. 3.5, Algorithm 1, Appendix B).

Per step: sample B training problems; roll out G trajectories each with the
current policy (vLLM, temperature 1.0, the single ``jump`` tool, <= 12 tool
calls); reward R = Dice(pred, gold) + tool-call success rate; advantage
A = R - mean(R over the group); update the policy with the clipped
policy-gradient objective of Eq. 4 (clip low 0.2, clip high 0.8) plus
beta * KL(pi_old || pi_theta), token-mean over policy-generated tokens.

Before training, the paper's sample filter is applied: each candidate problem
is rolled out with the untrained model and dropped if every rollout scores
zero Dice.

Scaled to the gym's budget: LoRA adapters on Qwen2.5-7B-Instruct instead of
full fine-tuning; fewer problems per step; a 4-rollout filter instead of 16.
Resumable: re-running with the same --output-dir continues from the last step.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
# compute nodes are offline: never let transformers/kernels reach the hub
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from data.repo_env.problems import load_problems  # noqa: E402

from .agent import NavEnv, dice, run_episodes  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch-prompts", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--mini-batches", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--clip-low", type=float, default=0.2)
    p.add_argument("--clip-high", type=float, default=0.8)
    p.add_argument("--beta", type=float, default=0.001)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tool-calls", type=int, default=12)
    p.add_argument("--max-total-tokens", type=int, default=12288)
    p.add_argument("--tool-reward", type=int, default=1, help="1: Dice + tool success (paper); 0: Dice only")
    p.add_argument("--filter-pool", type=int, default=640)
    p.add_argument("--filter-samples", type=int, default=4)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vllm-mem", type=float, default=0.0, help="0 = auto")
    p.add_argument("--max-hours", type=float, default=0.0, help="job-budget guard: exit (rc 3, no final adapter) after this many hours so the next job resumes; 0 = no limit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    t_start = time.time()
    out = Path(args.output_dir)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    log_path = out / "train_log.jsonl"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    # rollouts (vLLM) on the first GPU; the trainer on the second one if it is there and free,
    # otherwise next to vLLM on the first (shared nodes sometimes hand out a GPU that is in use)
    n_gpu = torch.cuda.device_count()
    split = False
    if n_gpu > 1:
        free, total = torch.cuda.mem_get_info(1)
        split = free > 0.8 * total
        if not split:
            print(f"[device] cuda:1 has only {free / 2**30:.1f} GiB free; training next to vLLM on cuda:0", flush=True)
    vllm_mem = args.vllm_mem or (0.85 if split else 0.40)
    llm = LLM(
        model=args.model, dtype="bfloat16", gpu_memory_utilization=vllm_mem,
        max_model_len=16384, enable_prefix_caching=True, generation_config="vllm",
        enable_lora=True, max_lora_rank=args.lora_rank, max_loras=1, seed=args.seed,
        **({"model_impl": os.environ["NAV_MODEL_IMPL"]} if os.environ.get("NAV_MODEL_IMPL") else {}),
    )
    device = torch.device("cuda:1" if split else "cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lcfg = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lcfg)
    # set training mode flag by flag: PreTrainedModel.train() would try to load hub kernels
    for module in model.modules():
        module.training = True
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    inner = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    env = NavEnv(tok, max_tool_calls=args.max_tool_calls, max_total_tokens=args.max_total_tokens)

    # ---------------------------------------------------------------- filter
    filt_path = out / "filtered.json"
    problems = {p["id"]: p for p in load_problems("swesmith")}
    if filt_path.exists():
        kept_ids = json.loads(filt_path.read_text())["kept"]
    else:
        ids = sorted(problems)
        rng_f = random.Random(args.seed)
        rng_f.shuffle(ids)
        pool = ids[: args.filter_pool]
        t0 = time.time()
        eps = [env.start(problems[i], s) for i in pool for s in range(args.filter_samples)]
        run_episodes(llm, env, eps, temperature=args.temperature, seed=args.seed + 999, log_every=4)
        best: dict[str, float] = {}
        for ep in eps:
            d = dice(ep.predictions, ep.problem["gold_functions"]) if ep.scored else 0.0
            best[ep.problem["id"]] = max(best.get(ep.problem["id"], 0.0), d)
        kept_ids = [i for i in pool if best.get(i, 0.0) > 0]
        filt_path.write_text(json.dumps({
            "pool": len(pool), "samples": args.filter_samples, "kept": kept_ids,
            "mean_best_dice": sum(best.values()) / max(len(best), 1), "seconds": round(time.time() - t0, 1),
            "tool_success": sum(e.tool_success for e in eps) / max(sum(e.tool_calls for e in eps), 1),
        }, indent=1))
        print(f"[filter] kept {len(kept_ids)} / {len(pool)} in {time.time() - t0:.0f}s", flush=True)
    if len(kept_ids) < args.batch_prompts:  # tiny pools (smoke tests): fall back to the whole pool
        ids = sorted(problems)
        random.Random(args.seed).shuffle(ids)
        kept_ids = ids[: max(args.filter_pool, args.batch_prompts)]
    order = list(kept_ids)
    random.Random(args.seed + 1).shuffle(order)

    # ---------------------------------------------------------------- resume
    state_path = out / "state.pt"
    start_step = 0
    adapter_dir: Path | None = None
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        start_step = st["step"]
        adapter_dir = Path(st["adapter"])
        set_peft_model_state_dict(model, load_file(str(adapter_dir / "adapter_model.safetensors")))
        opt.load_state_dict(st["optimizer"])
        print(f"[resume] from step {start_step} ({adapter_dir})", flush=True)

    def token_logprobs(ids_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
        h = inner(input_ids=ids_t[None], use_cache=False).last_hidden_state[0]
        pos = torch.nonzero(mask_t[1:] == 1).squeeze(-1)
        tgt = ids_t[pos + 1]
        hs = h[pos]
        outs = []
        for c in range(0, hs.shape[0], 1024):
            logits = lm_head(hs[c : c + 1024]).float()
            outs.append(torch.gather(F.log_softmax(logits, dim=-1), 1, tgt[c : c + 1024, None]).squeeze(1))
        return torch.cat(outs) if outs else torch.zeros(0, device=ids_t.device)

    # ----------------------------------------------------------------- train
    for step in range(start_step, args.steps):
        if args.max_hours and (time.time() - t_start) > args.max_hours * 3600:
            # never hand back a shorter run as if it were finished: exit without a
            # final adapter, and the next invocation resumes from state.pt
            print(f"[stop] job time budget reached before step {step}; resume to finish", flush=True)
            sys.exit(3)
        t0 = time.time()
        batch_ids = [order[(step * args.batch_prompts + k) % len(order)] for k in range(args.batch_prompts)]
        lora = LoRARequest(f"policy{step}", step + 1, str(adapter_dir.resolve())) if adapter_dir else None
        eps = [env.start(problems[i], g) for i in batch_ids for g in range(args.group_size)]
        run_episodes(llm, env, eps, temperature=args.temperature, seed=args.seed * 100_000 + step, lora_request=lora)
        t_roll = time.time() - t0

        rewards, dices = [], []
        for ep in eps:
            d = dice(ep.predictions, ep.problem["gold_functions"]) if ep.scored else 0.0
            r = (d + (ep.success_rate if args.tool_reward else 0.0)) if ep.scored else 0.0
            dices.append(d)
            rewards.append(r)
        adv = []
        for gi in range(args.batch_prompts):
            grp = rewards[gi * args.group_size : (gi + 1) * args.group_size]
            mean = sum(grp) / len(grp)
            adv.extend(r - mean for r in grp)
        train_items = [(ep, a) for ep, a in zip(eps, adv) if abs(a) > 1e-6 and sum(ep.mask) > 0]

        # old log-probs under the sampling policy (same parameters, before this step's updates)
        olds = []
        with torch.no_grad():
            for ep, _ in train_items:
                ids_t = torch.tensor(ep.tokens, device=device)
                mask_t = torch.tensor(ep.mask, device=device)
                olds.append(token_logprobs(ids_t, mask_t).detach())
        stats = {"pg": 0.0, "kl": 0.0, "clipfrac": 0.0, "tokens": 0}
        if train_items:
            idx = list(range(len(train_items)))
            rng.shuffle(idx)
            n_mb = max(1, min(args.mini_batches, len(idx)))
            for mb in range(n_mb):
                part = idx[mb::n_mb]
                n_tok = sum(int(sum(train_items[j][0].mask)) for j in part)
                opt.zero_grad(set_to_none=True)
                for j in part:
                    ep, a = train_items[j]
                    ids_t = torch.tensor(ep.tokens, device=device)
                    mask_t = torch.tensor(ep.mask, device=device)
                    new = token_logprobs(ids_t, mask_t)
                    old = olds[j]
                    ratio = torch.exp(new - old)
                    a_t = torch.tensor(a, device=device, dtype=new.dtype)
                    pg = -torch.minimum(ratio * a_t, torch.clamp(ratio, 1 - args.clip_low, 1 + args.clip_high) * a_t)
                    log_r = old - new
                    kl = torch.exp(-log_r) - 1 + log_r  # k3 estimator of KL(pi_old || pi_theta)
                    loss = (pg + args.beta * kl).sum() / max(n_tok, 1)
                    loss.backward()
                    with torch.no_grad():
                        stats["pg"] += float(pg.sum()) / max(n_tok, 1)
                        stats["kl"] += float(kl.sum()) / max(n_tok, 1)
                        stats["clipfrac"] += float(((ratio < 1 - args.clip_low) | (ratio > 1 + args.clip_high)).float().sum())
                        stats["tokens"] += int(new.numel())
                    del new, ratio, pg, kl, loss
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        new_dir = out / "adapters" / f"step_{step + 1:04d}"
        model.save_pretrained(str(new_dir))
        prev = adapter_dir
        adapter_dir = new_dir
        torch.save({"step": step + 1, "adapter": str(adapter_dir), "optimizer": opt.state_dict()}, state_path)
        if prev is not None and prev.exists():
            prev_step = int(prev.name.split("_")[-1])
            if prev_step % args.save_every != 0:
                shutil.rmtree(prev, ignore_errors=True)
        rec = {
            "step": step + 1,
            "mean_reward": sum(rewards) / len(rewards),
            "mean_dice": sum(dices) / len(dices),
            "tool_success": sum(e.tool_success for e in eps) / max(sum(e.tool_calls for e in eps), 1),
            "mean_tool_calls": sum(e.tool_calls for e in eps) / len(eps),
            "scored_frac": sum(1 for e in eps if e.scored) / len(eps),
            "mean_len": sum(len(e.tokens) for e in eps) / len(eps),
            "trained": len(train_items),
            "clipfrac": stats["clipfrac"] / max(stats["tokens"], 1),
            "pg": stats["pg"], "kl": stats["kl"],
            "t_rollout": round(t_roll, 1), "t_step": round(time.time() - t0, 1),
        }
        with log_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    if adapter_dir is not None:
        final = out / "final"
        if final.exists():
            shutil.rmtree(final)
        shutil.copytree(adapter_dir, final)
        print(f"[done] final adapter -> {final}", flush=True)


if __name__ == "__main__":
    main()
