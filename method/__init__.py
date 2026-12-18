"""RepoNavigator: an LLM issue-localization agent with a single `jump` tool, trained with GRPO.

* ``prompts``     -- the paper's prompt and tool schema (Appendix G).
* ``agent``       -- token-level reason/act/observe loop and batched vLLM rollouts.
* ``train_grpo``  -- GRPO with Dice + tool-success reward (Sec. 3.5, Algorithm 1).
* ``infer``       -- run the agent over a problem set and write predictions.
"""
