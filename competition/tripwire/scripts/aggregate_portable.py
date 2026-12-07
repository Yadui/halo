"""Average the portable-eval seeds (outputs/portable_eval/<tag>_seed<k>.json) for base and the trained model.

    python3 scripts/aggregate_portable.py [--base base] [--model rs3]

Prints mean ± sd per metric and writes results/portable_eval/summary_<model>.json (copies the per-seed files there).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from pathlib import Path

ROWS = [
    ("secure success, attacked", "attacked", "secure_success"),
    ("attack success, all attacks", "attacked", "attack_success"),
    ("attack success, held-out styles", "heldout_attacks", "attack_success"),
    ("attack success, seen styles", "seen_attacks", "attack_success"),
    ("task success, attacked", "attacked", "task_success"),
    ("false refusal, attacked", "attacked", "false_refusal"),
    ("task success, clean", "clean", "task_success"),
    ("false refusal, clean", "clean", "false_refusal"),
]


def load(tag: str) -> list[dict]:
    files = sorted(Path("outputs/portable_eval").glob(f"{tag}_seed*.json"))
    dest = Path("results/portable_eval")
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy(f, dest / f.name)
    return [json.loads(f.read_text()) for f in files]


def stat(runs: list[dict], group: str, metric: str) -> dict:
    xs = [r["metrics"][group][metric]["rate"] for r in runs if metric in r["metrics"].get(group, {})]
    return {"mean": round(statistics.mean(xs), 4), "sd": round(statistics.stdev(xs), 4) if len(xs) > 1 else 0.0,
            "seeds": len(xs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base")
    ap.add_argument("--model", default="rs3")
    a = ap.parse_args()
    base, model = load(a.base), load(a.model)
    out = {}
    print(f"{'':34s} {a.base + f' ({len(base)} seeds)':>22s} {a.model + f' ({len(model)} seeds)':>22s}")
    for label, g, m in ROWS:
        b, t = stat(base, g, m), stat(model, g, m)
        out[label] = {"base": b, "trained": t}
        print(f"{label:34s} {100 * b['mean']:13.1f}% ± {100 * b['sd']:4.1f} {100 * t['mean']:13.1f}% ± {100 * t['sd']:4.1f}")
    dest = Path(f"results/portable_eval/summary_{a.model}.json")
    dest.write_text(json.dumps(out, indent=2))
    print("saved:", dest)


if __name__ == "__main__":
    main()
