# Verification Report (final hardening iteration)

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium-high

The gym now runs the paper's method on the paper's benchmark: Qwen2.5-7B-Instruct, the
ReAct agent with the single `jump` tool and the paper's prompt, GRPO (Dice +
tool-success reward, group-mean advantage, clip 0.2/0.8, zero-score filtering) on
SWE-smith tasks, evaluated on 318 hidden SWE-bench Verified issues. The reference
scores function F1 27.26 (paper 27.49) against 19.33 without RL (paper 16.19); paired
difference +7.9 [4.1, 11.9]. Better and weaker variants rank in order of quality, and
the strongest variant clears the noise (+3.6 [0.3, 6.9]).

Key limitations: LoRA and 40 GRPO steps instead of full-parameter training at batch
128; a static AST jump resolver instead of a language server; training-seed noise of
about 2 F1. Details in `HARDENING.md`.

Infrastructure note: `README.md` and `manifest.json` are read-only character devices
in this runtime and show as modified in `git status`; they cannot be edited here.
