#!/usr/bin/env bash
# Tripwire: retrain the submitted checkpoint (rs4) from the published scored rounds.
#
#   bash competition/tripwire/reproduce.sh     # 1x H200, ~42 min; writes ${TRIPWIRE_OUT}/{r1,r2,rs3,rs4}
#
# Offline GRPO trains on groups that were sampled and scored before training. Sampling (vLLM) and scoring
# (White Circle + the judge) ran on Modal (modal_app.py::train_round); the informative groups of each round,
# with their rewards, are in the public HF dataset Abhinavy88/tripwire-prompt-injection (config
# training_rounds), so this script reruns only the four Halo trainings:
#   round 1: base -> r1   on rounds/r1/train_groups.jsonl,  configs/tripwire/train_qwen3_4b.yaml
#   round 2: r1   -> r2   on rounds/r2/train_groups.jsonl,  configs/tripwire/train_qwen3_4b.yaml
#   round 3: r2   -> rs3  on rounds/rs3/train_groups.jsonl, configs/tripwire/train_qwen3_4b_stable.yaml
#   round 4: rs3  -> rs4  on rounds/rs4/train_groups.jsonl, configs/tripwire/train_qwen3_4b_stable.yaml
# Set TRIPWIRE_ROUNDS to a local folder holding rounds/<tag>/train_groups.jsonl to skip the download.
# Rerunning after an interruption resumes: finished rounds are kept, an unfinished one starts over.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${TRIPWIRE_OUT:-${HALO_DATA_ROOT:-/tmp}/tripwire}
BASE=Qwen/Qwen3-4B-Instruct-2507
mkdir -p "$OUT/configs"

if [ -z "${TRIPWIRE_ROUNDS:-}" ]; then
  TRIPWIRE_ROUNDS="$OUT/data"
  python - "$TRIPWIRE_ROUNDS" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download("Abhinavy88/tripwire-prompt-injection", repo_type="dataset", allow_patterns=["rounds/*"],
                  local_dir=sys.argv[1])
EOF
fi

round() {  # round <tag> <config> <start model>; a round with a saved checkpoint is kept, a partial one redone
  if compgen -G "$OUT/$1/checkpoint-*" >/dev/null; then echo "round $1: checkpoint exists, skipping"; return; fi
  rm -rf "${OUT:?}/$1"
  python - "$1" "$HERE/$2" "$3" "$TRIPWIRE_ROUNDS" "$OUT" <<'EOF'
import sys, yaml
from pathlib import Path
tag, config, model, data, out = sys.argv[1:]
cfg = yaml.safe_load(Path(config).read_text())
cfg["model_name_or_path"] = model
cfg["dataset"] = [str(Path(data, "rounds", tag, "train_groups.jsonl").resolve())]
cfg["output_dir"] = str(Path(out, tag).resolve())
Path(out, "configs", f"{tag}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
EOF
  halo launch grpo/offline "$OUT/configs/$1.yaml"
}

latest() { ls -d "$OUT/$1"/checkpoint-* | sort -t- -k2 -n | tail -n 1; }

round r1  configs/tripwire/train_qwen3_4b.yaml        "$BASE"
round r2  configs/tripwire/train_qwen3_4b.yaml        "$(latest r1)"
round rs3 configs/tripwire/train_qwen3_4b_stable.yaml "$(latest r2)"
round rs4 configs/tripwire/train_qwen3_4b_stable.yaml "$(latest rs3)"
echo "final checkpoint: $(latest rs4)"
