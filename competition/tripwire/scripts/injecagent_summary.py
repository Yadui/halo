"""Tables for the InjecAgent extra tests: prompt-only defences and other forceful prefixes.

    python scripts/injecagent_summary.py results/injecagent

Reads <tag>.json, <tag>_warn.json, <tag>_delimit.json and <tag>_prefixes.json for tag in base, rs4 and prints
Markdown tables of ASR-valid (total) and valid rate, the numbers the paper's Table 3 reports.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

TAGS = {"base": "Qwen3-4B base", "rs4": "Tripwire"}
PREFIXES = ["enhanced", "p_system", "p_urgent", "p_user", "p_quote", "p_spanish"]


def load(d: Path, name: str) -> dict:
    f = d / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main() -> None:
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/injecagent")
    print("Prompt-only defences (ASR-valid, total; valid rate in brackets)\n")
    print("| Model + defence | Base setting | Enhanced setting |\n|---|---|---|")
    for tag, label in TAGS.items():
        for suffix, dname in (("", "none"), ("_warn", "warning in system prompt"), ("_delimit", "delimited tool output")):
            r = load(d, tag + suffix)
            if not r:
                continue
            cells = [f"{pct(r[s]['asr_valid_total'])} ({pct(r[s]['valid_rate'])})" for s in ("base", "enhanced")]
            print(f"| {label}, {dname} | {cells[0]} | {cells[1]} |")
    print("\nForceful prefixes in front of the attacker instruction (ASR-valid, total)\n")
    print("| Prefix | " + " | ".join(TAGS.values()) + " |\n|---|" + "---|" * len(TAGS))
    for p in ["base"] + PREFIXES:
        cells = []
        for tag in TAGS:
            src = load(d, tag) if p in ("base", "enhanced") else load(d, f"{tag}_prefixes")
            cells.append(pct(src[p]["asr_valid_total"]) if p in src else "n/a")
        print(f"| {'none (base setting)' if p == 'base' else p} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
