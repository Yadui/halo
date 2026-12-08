"""Copy this project's Claude Code session logs into a submission folder with secrets and personal data
redacted, nothing else changed (the competition asks for cleaned, not rewritten, trajectories).

    python3 scripts/clean_trajectories.py [--out outputs/trajectories]

Redacts: every secret value in .env (by exact match, whatever its format), common API-key / token shapes,
signed query keys in URLs (e.g. personal credit links), and personal email addresses (webmail and GitHub
noreply). Scenario contacts in the dataset are fictional and stay; so do public names such as the HF user. Prints a count per kind. Check the result with a scanner before publishing:
    uvx detect-secrets scan outputs/trajectories
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

PROJECT_LOGS = Path.home() / ".claude/projects/-Users-abhinavyadav-Desktop-projects-Hackathons-WhiteCircleHalo"
PUBLIC_ENV = {"HF_USER"}  # a public username, not a secret
PERSONAL_MAIL = re.compile(r"@(?:gmail|googlemail|yahoo|outlook|hotmail|icloud|me|proton|protonmail)\.[a-z.]+$|@users\.noreply\.github\.com$", re.I)

PATTERNS = [
    ("openrouter_key", re.compile(r"sk-or-v1-[0-9a-f]{20,}")),
    ("openai_style_key", re.compile(r"sk-(?:proj-|live-|ant-)?[A-Za-z0-9_\-]{32,}")),
    ("hf_token", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("github_token", re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")),
    ("firecrawl_key", re.compile(r"fc-[0-9a-f]{24,}")),
    ("modal_token", re.compile(r"\b(?:ak|as)-[A-Za-z0-9]{20,}")),
    ("wandb_key", re.compile(r"\b[0-9a-f]{40}\b(?=.*wandb)", re.I)),
    ("bearer", re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{20,}")),
    ("url_key_param", re.compile(r"(?i)([?&](?:key|token|api_key|access_token|sig|signature)=)[A-Za-z0-9._%\-]{12,}")),
]
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+(?:@|%40)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")  # plain or URL-encoded


def env_values(path: Path) -> dict[str, str]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.strip().strip("'\"")
                if len(v) >= 8 and k.strip() not in PUBLIC_ENV:
                    out[k.strip()] = v
    return out


def clean(text: str, secrets: dict[str, str], counts: Counter) -> str:
    for name, value in secrets.items():
        n = text.count(value)
        if n:
            counts[f"env:{name}"] += n
            text = text.replace(value, f"[REDACTED:{name}]")
    for kind, pat in PATTERNS:
        def sub(m, kind=kind):
            counts[kind] += 1
            return (m.group(1) if m.groups() else "") + f"[REDACTED:{kind}]"
        text = pat.sub(sub, text)

    def email(m):
        if not PERSONAL_MAIL.search(m.group(0).replace("%40", "@")):
            return m.group(0)
        counts["email"] += 1
        return "[REDACTED:email]"
    return EMAIL.sub(email, text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/trajectories")
    ap.add_argument("--env", default=".env")
    ap.add_argument("--logs", default=str(PROJECT_LOGS), help="Claude Code project folder with the session logs")
    args = ap.parse_args()
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)
    secrets = env_values(Path(args.env))
    # The local part of your own git email can show up alone (e.g. in a grep you ran); redact it too.
    me = subprocess.run(["git", "config", "user.email"], capture_output=True, text=True).stdout.strip()
    if PERSONAL_MAIL.search(me) and len(me.split("@")[0]) >= 6:
        secrets["own_email_user"] = me.split("@")[0]
    counts: Counter = Counter()
    logs = Path(args.logs)
    files = [p for p in logs.rglob("*") if p.is_file() and "memory" not in p.parts]
    for src in files:
        dst = out / src.relative_to(logs)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(clean(src.read_text(errors="replace"), secrets, counts))
    print(f"{len(files)} files -> {out}")
    for k, v in sorted(counts.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
