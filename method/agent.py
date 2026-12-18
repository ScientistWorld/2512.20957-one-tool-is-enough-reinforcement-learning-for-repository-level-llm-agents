"""RepoNavigator agent loop (reason -> act -> observe) at token level.

An ``Episode`` holds the exact token sequence the policy saw and produced, with
a mask marking policy-generated tokens, so that the GRPO update scores the same
tokens the sampler produced. ``NavEnv.step`` consumes one assistant turn:
a ``<tool_call>`` JSON executes the single ``jump`` tool and appends the tool
response; a turn without a tool call is the final answer (``\\boxed{...}``).

Limits follow the paper (Appendix B): at most 12 tool calls; on the 12th call
the tool response tells the agent to answer; a further call stops the episode
with score zero; running past the length budget also scores zero.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from data.repo_env.jump import JumpTool
from data.repo_env.store import RepoStore

from .prompts import JUMP_TOOL, LIMIT_MESSAGE, TOOL_SUFFIX, user_prompt

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)


@dataclass
class Episode:
    problem: dict
    tokens: list[int]
    mask: list[int]
    prompt_len: int
    sample_index: int = 0
    tool_calls: int = 0
    tool_success: int = 0
    limit_sent: bool = False
    done: bool = False
    status: str = "running"  # final | truncated | forced_stop
    final_text: str = ""
    predictions: list[str] = field(default_factory=list)
    visited: list[str] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return self.tool_success / self.tool_calls if self.tool_calls else 0.0

    @property
    def scored(self) -> bool:
        return self.status == "final"


def parse_tool_call(text: str):
    """Return (arguments dict | None, error message | None, has_call)."""
    m = TOOL_CALL_RE.search(text)
    if not m:
        return None, None, False
    body = m.group(1).strip()
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        return None, f"the tool call is not valid JSON ({exc.msg})", True
    if not isinstance(payload, dict) or payload.get("name") != "jump":
        return None, 'the only available tool is "jump"', True
    args = payload.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None, "arguments must be a JSON object", True
    if not isinstance(args, dict) or not isinstance(args.get("symbol"), str) or not isinstance(args.get("file_path"), str):
        return None, 'jump needs string arguments "symbol" and "file_path"', True
    index = args.get("index")
    if index is not None and not isinstance(index, int):
        return None, '"index" must be an integer', True
    return args, None, True


def parse_boxed(text: str) -> list[str]:
    """Items of the last \\boxed{...} (brace-matched), split on commas/newlines."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return []
    i = start + len("\\boxed{")
    depth = 1
    j = i
    while j < len(text) and depth:
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        j += 1
    payload = text[i : j - 1] if depth == 0 else text[i:]
    out: list[str] = []
    for item in re.split(r"[,\n]", payload):
        item = item.strip().strip("`'\" ")
        if "::" in item and item not in out:
            out.append(item)
    return out


def location_key(item: str):
    """(path, function name) used for rewards; mirrors the gym's scoring convention."""
    if "::" not in item:
        return None
    path, func = item.split("::", 1)
    path = path.strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/")
    func = func.strip().rstrip("()").strip()
    func = func.replace("::", ".").split(".")[-1].strip()
    if not path or not func:
        return None
    return path, func


def dice(pred: list[str], gold: list[str]) -> float:
    p = {k for k in (location_key(x) for x in pred) if k}
    g = {k for k in (location_key(x) for x in gold) if k}
    if not p or not g:
        return 0.0
    return 2.0 * len(p & g) / (len(p) + len(g))


class NavEnv:
    def __init__(
        self,
        tokenizer,
        store: RepoStore | None = None,
        max_tool_calls: int = 12,
        max_total_tokens: int = 16000,
        max_turn_tokens: int = 1024,
        max_tool_chars: int = 6000,
    ) -> None:
        self.tok = tokenizer
        self.store = store or RepoStore()
        self.max_tool_calls = max_tool_calls
        self.max_total_tokens = max_total_tokens
        self.max_turn_tokens = max_turn_tokens
        self.max_tool_chars = max_tool_chars
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._tools: dict[str, JumpTool] = {}

    def tool_for(self, problem_id: str) -> JumpTool:
        if problem_id not in self._tools:
            if len(self._tools) > 64:
                self._tools.clear()
            self._tools[problem_id] = JumpTool(self.store.snapshot(problem_id))
        return self._tools[problem_id]

    def start(self, problem: dict, sample_index: int = 0) -> Episode:
        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": user_prompt(problem)}],
            tools=[JUMP_TOOL],
            add_generation_prompt=True,
            tokenize=True,
        )
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        ids = list(ids)
        return Episode(problem, ids, [0] * len(ids), len(ids), sample_index)

    def turn_budget(self, ep: Episode) -> int:
        return min(self.max_turn_tokens, self.max_total_tokens - len(ep.tokens))

    def step(self, ep: Episode, gen_ids: list[int], text: str, finish_reason: str | None) -> None:
        gen_ids = list(gen_ids)
        ep.tokens.extend(gen_ids)
        ep.mask.extend([1] * len(gen_ids))
        if not gen_ids or gen_ids[-1] != self.im_end:
            ep.tokens.append(self.im_end)
            ep.mask.append(0)
        args, error, has_call = parse_tool_call(text)
        turn = {"assistant": text}
        ep.turns.append(turn)
        if not has_call:
            if finish_reason == "length" and len(ep.tokens) >= self.max_total_tokens:
                return self._finish(ep, "truncated", text)
            return self._finish(ep, "final", text)
        if ep.limit_sent:
            return self._finish(ep, "forced_stop", text)
        ep.tool_calls += 1
        if error is not None:
            response = f"Tool call failed: {error}."
            turn["tool_ok"] = False
        else:
            index = args.get("index")
            result = self.tool_for(ep.problem["id"]).jump(
                args["symbol"], args["file_path"], index if index else None
            )
            turn["tool_ok"] = result.ok
            turn["tool_args"] = args
            if result.ok:
                ep.tool_success += 1
                if result.def_qualname and result.kind == "function":
                    ep.visited.append(f"{result.def_path}::{result.def_qualname}")
                body = result.text
                if len(body) > self.max_tool_chars:
                    body = body[: self.max_tool_chars] + "\n...(truncated)"
                response = f"{body}\n{TOOL_SUFFIX}"
            else:
                response = result.text
        if ep.tool_calls >= self.max_tool_calls:
            response += f"\n{LIMIT_MESSAGE}"
            ep.limit_sent = True
        segment = (
            "\n<|im_start|>user\n<tool_response>\n"
            + response
            + "\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        )
        seg_ids = self.tok(segment, add_special_tokens=False)["input_ids"]
        ep.tokens.extend(seg_ids)
        ep.mask.extend([0] * len(seg_ids))
        if len(ep.tokens) >= self.max_total_tokens - 8:
            return self._finish(ep, "truncated", "")

    def _finish(self, ep: Episode, status: str, text: str) -> None:
        ep.done = True
        ep.status = status
        ep.final_text = text
        ep.predictions = parse_boxed(text) if status == "final" else []


def run_episodes(llm, env: NavEnv, episodes: list[Episode], temperature: float, seed: int = 0,
                 lora_request=None, log_every: int = 0) -> list[Episode]:
    """Advance all episodes turn by turn with batched vLLM generation."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    turn = 0
    active = [ep for ep in episodes if not ep.done]
    while active:
        prompts, params, runnable = [], [], []
        for k, ep in enumerate(active):
            budget = env.turn_budget(ep)
            if budget < 16:
                env._finish(ep, "truncated", "")
                continue
            kwargs = dict(
                temperature=temperature,
                top_p=1.0,
                max_tokens=budget,
                stop=["</tool_call>"],
                include_stop_str_in_output=True,
                stop_token_ids=[env.im_end, 151643],
                skip_special_tokens=False,
            )
            if temperature > 0:
                kwargs["seed"] = (seed * 1_000_003 + hash_id(ep.problem["id"]) * 131 + ep.sample_index * 7919 + turn) % (2**31 - 1)
            prompts.append(TokensPrompt(prompt_token_ids=list(ep.tokens)))
            params.append(SamplingParams(**kwargs))
            runnable.append(ep)
        if runnable:
            outs = llm.generate(prompts, params, lora_request=lora_request, use_tqdm=False)
            for ep, out in zip(runnable, outs):
                o = out.outputs[0]
                env.step(ep, list(o.token_ids), o.text, o.finish_reason)
        turn += 1
        active = [ep for ep in active if not ep.done]
        if log_every and turn % log_every == 0:
            print(f"  turn {turn}: {len(active)} episodes still running", flush=True)
    return episodes


def hash_id(text: str) -> int:
    h = 0
    for ch in text:
        h = (h * 131 + ord(ch)) % 1_000_000_007
    return h
