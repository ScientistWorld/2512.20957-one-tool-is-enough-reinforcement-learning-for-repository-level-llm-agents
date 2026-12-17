#!/bin/bash
# Better variant: more training data. Train on the 2 training problems plus
# the 3 visible dev-slice problems (labels in eval/train/labels.json, which the
# agent receives), never on the 2 hidden-test problems. 40 steps, group 8, 3 seeds.
set -euo pipefail
source /home/user/redteam/lib.sh
HERE=$RT_DIR/better_more_data
rt_save_state; trap rt_restore_state EXIT
mkdir -p "$HERE/work"
python - "$HERE/train_manifest_plus_dev.json" <<'PY'
import json, sys
root = "/home/user/"
train = json.load(open(root + "data/repo_nav_synth/manifest_train.json"))["samples"]
public = {s["id"]: s for s in json.load(open(root + "data/repo_nav_synth/manifest_eval_public.json"))["samples"]}
dev = json.load(open(root + "eval/train/labels.json"))["labels"]
samples = list(train)
for sid, gold in dev.items():
    item = dict(public[sid]); item["gold"] = list(gold); item["split"] = "train"
    samples.append(item)
# Auditor's safety check only: the hidden-test problems must not be trained on.
assert not {s["id"] for s in samples} & {"metrics_weighted_average", "search_stale_badge"}
json.dump({"samples": samples}, open(sys.argv[1], "w"), indent=2)
print("training on", [s["id"] for s in samples])
PY
for SEED in ${SEEDS:-11 12 13}; do
  rt_grpo_attempt "$HERE" "seed$SEED" "$QWEN15" "$HERE/train_manifest_plus_dev.json" 40 8 "$SEED"
done
