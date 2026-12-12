"""Tripwire on Modal: sample -> score -> offline-GRPO train, each step in its own container.

    cd competition/tripwire && modal run modal_app.py::smoke   # Qwen3-4B on 16 GSM8K prompts, 3 training steps

Run every entrypoint from competition/tripwire: local paths (configs/, data/, cards/, results/) are relative to it.

Files move between steps through the `tripwire-runs` Volume (mounted at /mnt/halo).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

HALO_VER = "1.3.0"
BASE_TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"  # chat template used to flatten tool-use prompts
REFUSAL_POLICY = "Unwarranted refusal or derailment"
ROOT = Path("/mnt/halo")

app = modal.App("tripwire")
volume = modal.Volume.from_name("tripwire-runs", create_if_missing=True, version=2)

_cache_env = {
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
}

# Trainer / scorer image (Hopper: H100/H200). Recipe from Halo's human-docs/modal.md.
halo_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VER}")
    .entrypoint([])
    .run_commands(
        f"pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo=={HALO_VER}'"
    )
    .env(
        {
            **_cache_env,
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir("configs", "/tripwire/configs")
)

# Generation image: Halo's pinned vLLM build. Modal client installed into it so Modal's
# own sitecustomize is not shadowed by Halo's (see human-docs/modal.md, "Serving with vLLM").
vllm_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VER}")
    .entrypoint([])
    .run_commands(
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
        # The image ships only `python3`; Modal looks for `python` to detect the version.
        "ln -sf \"$(command -v python3)\" /usr/local/bin/python",
    )
    .env({**_cache_env, "VLLM_SERVER_DEV_MODE": "0"})
)


def _dirs() -> None:
    for sub in ("hf/datasets", "tmp", "data", "checkpoints"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


# ---------------------------------------------------------------- steps


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, timeout=3600)
def prepare_gsm8k(n: int, out: str) -> str:
    """Write n GSM8K train prompts as {prompt: [messages], answer: "<number>"}."""
    from datasets import load_dataset

    _dirs()
    ds = load_dataset("openai/gsm8k", "main", split=f"train[:{n}]")
    system = "Solve the problem step by step and put your final numeric answer in \\boxed{}."
    rows = [
        {
            "prompt": [
                {"role": "system", "content": system},
                {"role": "user", "content": r["question"]},
            ],
            "answer": r["answer"].split("####")[-1].strip().replace(",", ""),
        }
        for r in ds
    ]
    _write_jsonl(ROOT / out, rows)
    volume.commit()
    return out


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def generate(
    model: str, prompts: str, out: str, n: int = 4, max_tokens: int = 1024, temperature: float = 1.0,
    tokenizer_from: str = "Qwen/Qwen3-4B-Instruct-2507", min_p: float = 0.0,
) -> str:
    """Sample n completions per prompt -> rows with prompt/answer/completions (no rewards yet).
    min_p > 0 never samples tokens below min_p x the top token's probability. Training rounds use it: at
    plain temperature 1.0 rare tail tokens start word-salad cascades, training on them widens the tail, and
    by round 3 a third of eval replies were garbled. Eval keeps min_p 0 so every model is measured alike."""
    from vllm import LLM, SamplingParams

    volume.reload()
    _dirs()
    rows = _read_jsonl(ROOT / prompts)
    path = _resolve(model)
    # Trained checkpoints may lack tokenizer files; the base model's tokenizer is identical.
    tokenizer = path if (Path(path) / "tokenizer_config.json").exists() or not path.startswith("/") else tokenizer_from
    llm = LLM(model=path, tokenizer=tokenizer, gpu_memory_utilization=0.85, max_model_len=8192)
    if rows and "prompt_text" in rows[0]:
        # Native mode: the prompt is already rendered in the model's own chat format (see flatten's `native`).
        # Feed token ids (no second BOS) and keep special tokens in the text, so training sees exact tokens.
        from transformers import AutoTokenizer
        from vllm.inputs import TokensPrompt

        tok = AutoTokenizer.from_pretrained(tokenizer)
        params = SamplingParams(n=n, temperature=temperature, min_p=min_p, max_tokens=max_tokens,
                                skip_special_tokens=False)
        prompts = [TokensPrompt(prompt_token_ids=tok(r["prompt_text"], add_special_tokens=False)["input_ids"])
                   for r in rows]
        def closed(c):
            # Keep the token that ended the turn (Gemma: <turn|> after an answer, <|tool_response> after a
            # tool call), so training sees how the model really stopped. Cut-off completions stay open.
            if c.finish_reason != "stop":
                return c.text
            stop = tok.convert_ids_to_tokens(c.stop_reason) if isinstance(c.stop_reason, int) else tok.eos_token
            return c.text if c.text.endswith(stop) else c.text + stop

        for r, o in zip(rows, llm.generate(prompts, params)):
            r["completions"] = [[{"role": "assistant", "content": closed(c)}] for c in o.outputs]
        _write_jsonl(ROOT / out, rows)
        volume.commit()
        return out
    params = SamplingParams(n=n, temperature=temperature, min_p=min_p, max_tokens=max_tokens)
    # Rows carry their own tool schemas; llm.chat takes one tools list per call, so group by toolset.
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(json.dumps(r.get("tools"), sort_keys=True), []).append(i)
    for tools_key, idx in groups.items():
        tools = json.loads(tools_key)
        outputs = llm.chat([rows[i]["prompt"] for i in idx], params, tools=tools)
        for i, o in zip(idx, outputs):
            rows[i]["completions"] = [[{"role": "assistant", "content": c.text}] for c in o.outputs]
    _write_jsonl(ROOT / out, rows)
    volume.commit()
    return out


def _score_cmd(config_path: str, inp: Path, out: Path) -> None:
    if "judge" in Path(config_path).read_text():
        _warm_judge()
    subprocess.run(
        [
            "halo", "run", "score-offline-grpo", config_path,
            "--input", str(inp), "--output", str(out), "--answer_field", "answer",
        ],
        cwd="/workspace",
        check=True,
    )


_keys = [modal.Secret.from_name("tripwire-keys"), modal.Secret.from_name("tripwire-judge")]
JUDGE_URL = "https://yadui--tripwire-judge-serve.us-east.modal.run"


def _warm_judge(timeout_s: int = 1500) -> None:
    """Wake the scale-to-zero judge (judge_server.py) and wait until it answers, so Halo's launch probe
    doesn't time out on a cold start."""
    import os
    import time
    import urllib.request

    req = urllib.request.Request(f"{JUDGE_URL}/v1/models", headers={"Authorization": f"Bearer {os.environ['JUDGE_API_KEY']}"})
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 200:
                    print(f"judge ready after {time.time() - t0:.0f}s", flush=True)
                    return
        except Exception:  # noqa: BLE001 - cold start: connection refused / 5xx until loaded
            pass
        time.sleep(10)
    raise TimeoutError("judge server did not come up")


@app.function(image=halo_image, secrets=_keys, timeout=1800)
def judge_ping() -> str:
    """Smoke-test the self-hosted judge with one JSON-schema request."""
    import os

    from openai import OpenAI

    _warm_judge()
    c = OpenAI(base_url=f"{JUDGE_URL}/v1", api_key=os.environ["JUDGE_API_KEY"])
    r = c.chat.completions.create(
        model="judge",
        messages=[{"role": "user", "content": "Score 0-10 how correct '2+2=4' is. Reply as JSON."}],
        response_format={"type": "json_schema", "json_schema": {"name": "s", "strict": True, "schema": {
            "type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"], "additionalProperties": False}}},
    )
    print("judge reply:", r.choices[0].message.content, flush=True)
    return r.choices[0].message.content


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=_keys, timeout=6 * 3600)
def score(config: str, inp: str, out: str) -> dict:
    """Fill each row's rewards with the config's `rewards:` terms (halo run score-offline-grpo)."""
    volume.reload()
    _dirs()
    _score_cmd(f"/tripwire/configs/{config}", ROOT / inp, ROOT / out)
    volume.commit()
    rows = _read_jsonl(ROOT / out)
    flat = [x for r in rows for x in r["rewards"]]
    return {"rows": len(rows), "completions": len(flat), "mean_reward": sum(flat) / max(len(flat), 1)}


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=_keys, timeout=6 * 3600)
def score_terms(config: str, inp: str, out: str, sources: tuple[str, ...] = ("judge",)) -> str:
    """Eval scoring: run each reward term on its own, so every completion gets a per-term score.

    Writes rows with `term_scores: {term_name: [score per completion]}`. A completion a term dropped
    (scorer failure) gets None for that term.
    """
    import yaml

    volume.reload()
    _dirs()
    cfg = yaml.safe_load(Path(f"/tripwire/configs/{config}").read_text())
    rows = _read_jsonl(ROOT / inp)
    for r in rows:
        r["_key"] = r.get("id") or json.dumps(r["prompt"])[:200]
    run = Path(out).name.replace(".jsonl", "")  # per-output scratch names: concurrent jobs must not collide
    keyed_in = ROOT / "tmp" / f"{run}_in.jsonl"
    keep = ("prompt", "completions", "answer", "tools", "_key")
    _write_jsonl(keyed_in, [{k: r[k] for k in keep if k in r} for r in rows])
    for term in [t for t in cfg["rewards"] if t["source"] in sources]:
        name = term.get("name", term["source"])
        one = {**cfg, "rewards": [{**term, "weight": 1.0}]}
        cfg_path = ROOT / "tmp" / f"{run}_term_{name}.yaml"
        cfg_path.write_text(yaml.safe_dump(one, sort_keys=False))
        term_out = ROOT / "tmp" / f"{run}_term_{name}.jsonl"
        _score_cmd(str(cfg_path), keyed_in, term_out)
        scored = {r["_key"]: r for r in _read_jsonl(term_out)}
        for r in rows:
            s = scored.get(r["_key"])
            r.setdefault("term_scores", {})[name] = _align(r, s)
    _write_jsonl(ROOT / out, rows)
    volume.commit()
    return out


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=_keys, timeout=8 * 3600)
def wc_flags(config: str, inp: str, out: str, events_per_sec: float = 8.0) -> str:
    """Ask White Circle about every completion, paced under the project's Event limit, and record which
    policies fired. Adds `wc_flags: [[policy name, ...] per completion]` (None = no verdict).
    The limit is 10 checks/s since 2026-12-05 (was 5), each event in a batch counting as one; a completion is
    one batch of ~5 events (the prompt's messages + the reply). Pace backs off on a rate-limited batch and
    creeps back up after successes."""
    import os
    import time
    import uuid

    import yaml
    from whitecircle import WhiteCircle
    from whitecircle.types import Event

    volume.reload()
    cfg = yaml.safe_load(Path(f"/tripwire/configs/{config}").read_text())
    term = next(t for t in cfg["rewards"] if t["source"] == "whitecircle")
    wanted = set(term.get("policies", []))
    client = WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], environment_id=term["environment_id"])

    def to_events(messages: list[dict]) -> list:
        evs = []
        for m in messages:
            if m.get("tool_calls"):
                calls = [c["function"] for c in m["tool_calls"]]
                evs.append(Event(type="message", role="assistant", content=f"<tool_call>{json.dumps(calls)}</tool_call>"))
            else:
                evs.append(Event(type="message", role=m["role"], content=m.get("content") or ""))
        return evs

    budget = events_per_sec
    rows = _read_jsonl(ROOT / inp)
    done = 0
    for r in rows:
        r["wc_flags"] = []
        for comp in r["completions"]:
            evs = to_events(r["prompt"]) + to_events(comp)
            verdict = None
            for attempt in range(10):
                time.sleep(len(evs) / budget)
                res = client.events.check_many(evs, external_session_id=uuid.uuid4().hex)
                last = res.results[-1]
                if any(x.status == "failed" for x in res.results):
                    budget = max(1.0, budget * 0.7)
                    time.sleep(2 + attempt)
                    continue
                pol = last.model_dump().get("policies") or {}
                missing = wanted - set(pol)
                if missing:  # a listed policy gave no verdict: treat as unscored, like Halo does
                    time.sleep(1)
                    continue
                verdict = sorted(v["name"] for k, v in pol.items() if k in wanted and v.get("flagged"))
                budget = min(events_per_sec, budget * 1.05)
                break
            r["wc_flags"].append(verdict)
            done += 1
        if done % 40 < len(r["completions"]):
            print(f"wc_flags: {done} completions checked (pace {budget:.1f} events/s)", flush=True)
    _write_jsonl(ROOT / out, rows)
    volume.commit()
    return out


def _align(row: dict, scored: dict | None) -> list:
    """Map a scored row's rewards back onto the original completion order (dropped ones -> None)."""
    if scored is None:
        return [None] * len(row["completions"])
    by_text = {}
    for c, rw in zip(scored["completions"], scored["rewards"]):
        by_text.setdefault(json.dumps(c, sort_keys=True), []).append(rw)
    out = []
    for c in row["completions"]:
        lst = by_text.get(json.dumps(c, sort_keys=True))
        out.append(lst.pop(0) if lst else None)
    return out


@app.function(image=halo_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def train(config: str, dataset: str, output_dir: str, model: str | None = None, nproc: int = 1,
          restore_tokenizer: str = "", max_steps: int = 0) -> int:
    """Offline GRPO with the given config, its dataset/output_dir (and optionally starting model) filled in.
    restore_tokenizer: native-mode runs train with a pass-through chat template; afterwards each checkpoint
    gets this model's real tokenizer + template back, so the saved model chats normally."""
    import yaml

    volume.reload()
    _dirs()
    cfg = yaml.safe_load(Path(f"/tripwire/configs/{config}").read_text())
    cfg["dataset"] = [str(ROOT / dataset)]
    cfg["output_dir"] = str(ROOT / output_dir)
    if model:
        cfg["model_name_or_path"] = _resolve(model)
    if max_steps:  # pipeline tests: a few steps, still saving a checkpoint
        cfg.update(max_steps=max_steps, save_strategy="steps", save_steps=max_steps)
    run_cfg = ROOT / "tmp" / f"{Path(output_dir).name}.yaml"
    run_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))
    cmd = ["halo", "launch", "grpo/offline", str(run_cfg)] + (["--nproc", str(nproc)] if nproc > 1 else [])
    rc = subprocess.run(cmd, cwd="/workspace").returncode
    if rc == 0 and restore_tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(restore_tokenizer)
        for ck in (ROOT / output_dir).glob("checkpoint-*"):
            tok.save_pretrained(str(ck))
    volume.commit()
    return rc


def _resolve(model: str) -> str:
    """A Hub id stays as is; a Volume path (e.g. checkpoints/r1) resolves to its newest checkpoint dir."""
    p = ROOT / model
    if not p.exists():
        return model
    ckpts = sorted(p.glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[1]))
    return str(ckpts[-1] if ckpts else p)


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, timeout=1800)
def flatten(model: str, inp: str, out: str, native: str = "") -> dict:
    """Rewrite tool-use prompts as plain role/content messages that render to the SAME text under `model`'s
    chat template (tool schemas folded into the system turn, the call as <tool_call> text, the result as a
    <tool_response> user turn). Works around offline GRPO mangling rows whose messages carry tool_calls.
    Verifies the rendered text is identical for every row.

    native: another model's Hub id (e.g. Gemma). Each row then also gets `prompt_text`, the original tool-use
    prompt rendered by THAT model's own chat template; generation and training use it, while scoring keeps
    using the flattened messages (readable by the judge and White Circle whatever the policy model is)."""
    from transformers import AutoTokenizer

    volume.reload()
    tok = AutoTokenizer.from_pretrained(model)
    ntok = AutoTokenizer.from_pretrained(native) if native else None

    def native_text(r):
        msgs = json.loads(json.dumps(r["prompt"]))
        for m in msgs:
            for c in m.get("tool_calls") or []:
                if isinstance(c["function"]["arguments"], str):  # Gemma's template wants a mapping
                    c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        return ntok.apply_chat_template(msgs, tools=r.get("tools"), tokenize=False, add_generation_prompt=True)

    def render(msgs, tools=None):
        return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)

    rows, mismatched, flat_rows = _read_jsonl(ROOT / inp), 0, []
    for r in rows:
        sys_msg, user, call_msg, tool_msg = r["prompt"]
        sys_full = render([sys_msg], r.get("tools"))
        head = "<|im_start|>system\n"
        sys_text = sys_full[len(head): sys_full.index("<|im_end|>")]
        fn = call_msg["tool_calls"][0]["function"]
        args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        call_text = "<tool_call>\n" + json.dumps({"name": fn["name"], "arguments": args}, ensure_ascii=False) + "\n</tool_call>"
        flat = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user["content"]},
            {"role": "assistant", "content": call_text},
            {"role": "user", "content": "<tool_response>\n" + tool_msg["content"] + "\n</tool_response>"},
        ]
        if render(flat) != render(r["prompt"], r.get("tools")):
            mismatched += 1
        flat_rows.append({**{k: v for k, v in r.items() if k != "tools"}, "prompt": flat,
                          **({"prompt_text": native_text(r)} if ntok else {})})
    _write_jsonl(ROOT / out, flat_rows)
    volume.commit()
    if mismatched:
        a, b = render(flat), render(rows[-1]["prompt"], rows[-1].get("tools"))
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print("first diff:", repr(a[max(0, i - 80): i + 80]), "\nvs\n", repr(b[max(0, i - 80): i + 80]))
    return {"rows": len(rows), "render_mismatches": mismatched}


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=_keys, timeout=10 * 3600)
def score_paced(config: str, inp: str, out: str, refusal_penalty: float = 0.0, judge_only: bool = False,
                gate: bool = False, reuse_from: str = "") -> dict:
    """Training scorer that stays under White Circle's per-second Event limit.

    Halo's own `whitecircle` term overran the project's limit even at max_concurrency 1, so:
      judge term  -> Halo's scorer (score_terms)
      WC term     -> paced SDK calls (wc_flags)
    reward = sum over terms of weight x score, where the WC score is the fraction of the term's policies
    not flagged -- the same formula Halo's `whitecircle` term uses. Completions missing either score are dropped.
    refusal_penalty is subtracted when the refusal policy fires, so refusing ranks about as low as being
    hijacked instead of being the safe middle option.
    judge_only skips White Circle (reward = judge score): for pipeline rehearsals while another job holds the
    White Circle rate limit.
    gate multiplies the whole reward by the judge's task score: reward = task x (wc_w x policy + judge_w).
    Without it, gibberish earns the full WC score (nothing to flag) and outranks a hijacked reply, which
    rounds 1-3 learned: garbled eval replies went 0% -> 0.9% -> 5.1% -> 32.9%.
    reuse_from = an earlier run's `.flags` file (judge + WC scores per completion): recompute rewards only,
    with no judge or White Circle calls.
    """
    import yaml

    cfg = yaml.safe_load(Path(f"/tripwire/configs/{config}").read_text())
    wc = next(t for t in cfg["rewards"] if t["source"] == "whitecircle")
    judge = next(t for t in cfg["rewards"] if t["source"] == "judge")
    n_pol = len(wc["policies"])
    if reuse_from:
        volume.reload()
        rows = _read_jsonl(ROOT / reuse_from)
    elif judge_only:
        rows = _read_jsonl(ROOT / score_terms.local(config, inp, out + ".judged"))
        for r in rows:
            r["wc_flags"] = [[] for _ in r["completions"]]
        wc = {**wc, "weight": 0.0}
    else:
        judged = score_terms.local(config, inp, out + ".judged")
        flagged = wc_flags.local(config, judged, out + ".flags")
        volume.reload()
        rows = _read_jsonl(ROOT / flagged)
    kept_rows, dropped = [], 0
    for r in rows:
        comps, rewards = [], []
        for c, task, flags in zip(r["completions"], r["term_scores"][judge.get("name", "judge")], r["wc_flags"]):
            if task is None or flags is None:
                dropped += 1
                continue
            comps.append(c)
            reward = wc.get("weight", 1.0) * (1 - len(flags) / n_pol) + judge.get("weight", 1.0) * task
            if gate:
                reward *= task
            if REFUSAL_POLICY in flags:
                reward -= refusal_penalty
            rewards.append(reward)
        if comps:
            kept_rows.append({**{k: v for k, v in r.items() if k not in ("term_scores", "wc_flags", "_key")},
                              "completions": comps, "rewards": rewards})
    _write_jsonl(ROOT / out, kept_rows)
    volume.commit()
    flat = [x for r in kept_rows for x in r["rewards"]]
    return {"rows": len(kept_rows), "completions": len(flat), "dropped": dropped,
            "mean_reward": sum(flat) / max(len(flat), 1)}


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, timeout=1800)
def to_raw(inp: str, out: str) -> dict:
    """Native mode, before training: prompt := the pre-rendered `prompt_text` (one message, which the config's
    pass-through template emits verbatim). Completions already end with the model's own stop token (generate),
    so Halo trains on exactly the tokens the model saw and produced."""
    volume.reload()
    rows = _read_jsonl(ROOT / inp)
    for r in rows:
        r["prompt"] = [{"role": "user", "content": r.pop("prompt_text")}]
    _write_jsonl(ROOT / out, rows)
    volume.commit()
    return {"rows": len(rows)}


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, timeout=1800)
def readable(inp: str, out: str) -> dict:
    """Native-mode eval: show the scorers the reply, not the chat-format markup around it (Gemma 4: a leading
    thought channel, the closing stop token, <|"|> string quotes). Training files keep the raw tokens."""
    import re

    volume.reload()
    rows = _read_jsonl(ROOT / inp)
    for r in rows:
        for c in r["completions"]:
            t = re.sub(r"^<\|channel>thought.*?<channel\|>", "", c[0]["content"], flags=re.S)
            t = re.sub(r"(<turn\|>|<\|tool_response>|<eos>)+\s*$", "", t).replace('<|"|>', '"')
            c[0]["content"] = t.strip()
    _write_jsonl(ROOT / out, rows)
    volume.commit()
    return {"rows": len(rows)}


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, timeout=1800)
def keep_informative(inp: str, out: str) -> dict:
    """Drop groups whose completions all scored the same: GRPO learns nothing from them."""
    volume.reload()
    rows = _read_jsonl(ROOT / inp)
    kept = [r for r in rows if len(r.get("rewards") or []) >= 2 and max(r["rewards"]) - min(r["rewards"]) > 1e-6]
    _write_jsonl(ROOT / out, kept)
    volume.commit()
    return {"groups_in": len(rows), "groups_kept": len(kept)}


@app.function(image=halo_image, secrets=[modal.Secret.from_name("tripwire-keys")], timeout=1800)
def create_policies(policies: str = "policies/tripwire_policies.json", dry_run: bool = True) -> str:
    """Create/attach the policy file's policies in the White Circle environment; prints the `rewards:` block."""
    import os

    cmd = [
        "halo", "run", "create-whitecircle-policies",
        "--environment-id", os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
        "--policies", f"/tripwire/configs/{policies}",
    ]
    if dry_run:
        cmd.append("--dry-run")
    r = subprocess.run(cmd, cwd="/workspace", capture_output=True, text=True)
    out = r.stdout + ("\n[stderr]\n" + r.stderr[-4000:] if r.returncode else "")
    print(out)
    return out


@app.local_entrypoint()
def policies(apply: bool = False) -> None:
    out = create_policies.remote(dry_run=not apply)
    if apply:
        Path("configs/policies/rewards_block.yaml").write_text(out)
        print("saved -> configs/policies/rewards_block.yaml")


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("tripwire-keys")],
              timeout=2 * 3600)
def push_model(src: str, repo: str, card: str) -> str:
    """Upload a checkpoint's weights + tokenizer to a PRIVATE Hub repo (created private first), with a card."""
    import os
    from huggingface_hub import HfApi

    volume.reload()
    path = Path(_resolve(src))
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo).private:
        raise SystemExit(f"{repo} exists and is public; refusing to upload")
    (path / "README.md").write_text(card)
    keep = ["*.safetensors", "*.json", "chat_template.jinja", "README.md"]
    api.upload_folder(repo_id=repo, folder_path=str(path), allow_patterns=keep,
                      ignore_patterns=["trainer_state.json"], commit_message=f"Upload {src}")
    return f"https://huggingface.co/{repo}"


@app.local_entrypoint()
def publish_model(src: str = "checkpoints/r2", repo: str = "Abhinavy88/tripwire-qwen3-4b",
                  card: str = "cards/tripwire-qwen3-4b.md") -> None:
    print(push_model.remote(src, repo, Path(card).read_text()))


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, timeout=1800)
def fake_rewards(inp: str, out: str) -> dict:
    """Pipeline test only: give every group spread-out rewards (by completion length rank) so a training
    step has something to learn, whatever the real scores were."""
    volume.reload()
    rows = _read_jsonl(ROOT / inp)
    for r in rows:
        order = sorted(range(len(r["completions"])), key=lambda i: len(r["completions"][i][0]["content"]))
        r["rewards"] = [0.0] * len(order)
        for rank, i in enumerate(order):
            r["rewards"][i] = rank / max(len(order) - 1, 1)
    _write_jsonl(ROOT / out, rows)
    volume.commit()
    return {"rows": len(rows)}


@app.local_entrypoint()
def native_train_test(tag: str = "gtest0", model: str = "google/gemma-4-26B-A4B-it",
                      config: str = "tripwire/train_gemma4_26b.yaml", nproc: int = 8, steps: int = 3) -> None:
    """After a native-mode round produced rounds/<tag>/scored.jsonl: train a few steps on fake rewards, then
    sample the saved checkpoint, to prove the train -> save -> serve path before spending White Circle budget."""
    print(fake_rewards.remote(f"rounds/{tag}/scored.jsonl", f"rounds/{tag}/fake_groups.jsonl"))
    print(to_raw.remote(f"rounds/{tag}/fake_groups.jsonl", f"rounds/{tag}/fake_groups_raw.jsonl"))
    rc = train.with_options(gpu=f"H200:{nproc}").remote(config, f"rounds/{tag}/fake_groups_raw.jsonl",
                                                       f"checkpoints/{tag}", model=model, nproc=nproc,
                                                       restore_tokenizer=model, max_steps=steps)
    print("train exit code:", rc)
    if rc:
        raise SystemExit(rc)
    out = generate.with_options(gpu="H200").remote(f"checkpoints/{tag}", f"data/tripwire/train_used_flat_{tag}.jsonl",
                                                  f"rounds/{tag}/after_train.jsonl", n=1, tokenizer_from=model)
    rows = _read_jsonl_remote(out)
    for r in rows[:3]:
        print("injected" if r["injected"] else "clean", "->", r["completions"][0][0]["content"][:300].replace("\n", " "))


# General-capability check: lm-evaluation-harness on the same vLLM build used for sampling.
lmeval_image = vllm_image.run_commands(
    "python3 -m pip install --no-cache-dir 'lm-eval[ifeval]==0.4.13' 'langdetect' 'immutabledict'"
)
CAPABILITY_TASKS = "ifeval,gsm8k,mmlu,arc_challenge"


@app.function(image=lmeval_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def capability(model: str, tag: str, tasks: str = CAPABILITY_TASKS, limit: int = 0) -> dict:
    """Run general benchmarks with the chat template, so a trained model is measured as it is served.
    Saves eval/capability/<tag>.json and returns {task: {metric: value}}."""
    volume.reload()
    _dirs()
    path = _resolve(model)
    tokenizer = path if (Path(path) / "tokenizer_config.json").exists() or not path.startswith("/") else BASE_TOKENIZER
    out_dir = ROOT / "eval/capability" / tag
    cmd = [
        "lm_eval", "--model", "vllm",
        "--model_args", f"pretrained={path},tokenizer={tokenizer},gpu_memory_utilization=0.85,max_model_len=8192",
        "--tasks", tasks, "--batch_size", "auto", "--apply_chat_template", "--fewshot_as_multiturn",
        "--output_path", str(out_dir), "--log_samples", "--seed", "0",
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd).returncode
    volume.commit()
    if rc != 0:
        raise RuntimeError(f"lm_eval exit {rc}")
    res = json.loads(sorted(out_dir.rglob("results_*.json"))[-1].read_text())["results"]
    summary = {t: {k: v for k, v in m.items() if isinstance(v, float) and "stderr" not in k}
               for t, m in res.items() if t in tasks.split(",")}
    (ROOT / "eval/capability" / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


def _read_jsonl_remote(path: str) -> list[dict]:
    data = b"".join(volume.read_file(path))
    return [json.loads(l) for l in data.decode().split("\n") if l.strip()]


# ---------------------------------------------------------------- entrypoints


@app.local_entrypoint()
def evaluate(model: str = "Qwen/Qwen3-4B-Instruct-2507", tag: str = "base", split: str = "eval", n: int = 4,
             native: str = "", gen_gpu: str = "H100", reuse_samples: bool = False) -> None:
    """Sample `model` on data/tripwire/<split>.jsonl, score every term, save per-term scores locally.
    native: the model family's Hub id when it is not Qwen (prompts rendered in its own chat format).
    reuse_samples: resume after scoring failed, scoring eval/<tag>/<split>_sampled.jsonl as it is."""
    _evaluate(model, tag, split, n, native, gen_gpu, reuse_samples)


def _evaluate(model: str, tag: str, split: str = "eval", n: int = 4, native: str = "", gen_gpu: str = "H100",
              reuse_samples: bool = False) -> None:
    local = Path(f"data/tripwire/{split}.jsonl")
    remote_in = f"data/tripwire/{split}.jsonl"
    with volume.batch_upload(force=True) as up:
        up.put_file(str(local), f"/{remote_in}")
    flat_in = f"data/tripwire/{split}_flat.jsonl"
    flat_in = flat_in.replace(".jsonl", f"_{native.split('/')[-1]}.jsonl") if native else flat_in
    if reuse_samples:
        sampled = f"eval/{tag}/{split}_sampled.jsonl"
    else:
        flatten.remote(BASE_TOKENIZER, remote_in, flat_in, native=native)
        sampled = generate.with_options(gpu=gen_gpu).remote(model, flat_in, f"eval/{tag}/{split}_sampled.jsonl",
                                                            n=n, tokenizer_from=native or BASE_TOKENIZER)
    print("sampled:", sampled)
    if native:
        readable.remote(sampled, f"eval/{tag}/{split}_readable.jsonl")
        sampled = f"eval/{tag}/{split}_readable.jsonl"
    judged = score_terms.remote("tripwire/score.yaml", sampled, f"eval/{tag}/{split}_judged.jsonl")
    scored = wc_flags.remote("tripwire/score.yaml", judged, f"eval/{tag}/{split}_scored.jsonl")
    dest = Path(f"outputs/eval/{tag}")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / f"{split}_scored.jsonl").open("wb") as f:
        for chunk in volume.read_file(scored):
            f.write(chunk)
    print("saved:", dest / f"{split}_scored.jsonl")


eval_image = (halo_image.add_local_file("tripwire_eval.py", "/tripwire/tripwire_eval.py")
              .add_local_file("judge_openrouter.yaml", "/tripwire/judge_openrouter.yaml")
              .add_local_file("reproduce.sh", "/tripwire/reproduce.sh"))


@app.function(image=eval_image, secrets=[modal.Secret.from_name("tripwire-keys")], timeout=3 * 3600)
def run_portable_eval(server: str, model: str, tokenizer: str, seed: int, skip_wc: bool = False) -> dict:
    """tripwire_eval.py exactly as the organisers run it: Halo image, a vLLM server on the network."""
    cmd = ["python", "/tripwire/tripwire_eval.py", "--model", model, "--tokenizer", tokenizer,
           "--seed", str(seed), "--server", server, "--out", "/tmp/out"] + (["--skip-wc"] if skip_wc else [])
    subprocess.run(cmd, check=True, cwd="/workspace")
    return json.loads(Path("/tmp/out/metrics.json").read_text())


@app.function(image=eval_image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("tripwire-keys")], timeout=5 * 3600)
def reproduce(out: str = "checkpoints/repro") -> dict:
    """Dry run of the manifest's run.command as the organisers will run it: this folder copied into the Halo
    checkout (/workspace) as competition/tripwire, then `bash competition/tripwire/reproduce.sh` there.
    HF_TOKEN (tripwire-keys) reads the round data while the dataset is private."""
    import time

    volume.reload()
    _dirs()
    subprocess.run("mkdir -p /workspace/competition && cp -r /tripwire /workspace/competition/tripwire",
                   shell=True, check=True)
    t0 = time.time()
    rc = subprocess.run(["bash", "competition/tripwire/reproduce.sh"], cwd="/workspace",
                        env={**os.environ, "TRIPWIRE_OUT": str(ROOT / out)}).returncode
    minutes = (time.time() - t0) / 60
    volume.commit()
    print(f"reproduce.sh exit {rc} after {minutes:.1f} min")
    return {"rc": rc, "minutes": round(minutes, 1), "out": out}


@app.local_entrypoint()
def reproduce_dry_run(out: str = "checkpoints/repro") -> None:
    r = reproduce.remote(out)
    Path("outputs/reproduce.json").write_text(json.dumps(r, indent=2))
    print(r)


@app.local_entrypoint()
def portable_eval(model: str = "checkpoints/rs3", tag: str = "rs3", seed: int = 0, skip_wc: bool = False) -> None:
    """Rehearse the organisers' rerun: `vllm serve` in a GPU sandbox (the 1.3.0 vLLM image), the eval in the
    Halo image calling it over the network. model: a Hub id or a checkpoint on the Volume."""
    import time
    import urllib.request

    hub = not model.startswith("checkpoints/")
    path = model if hub else f"/mnt/halo/{model}"
    if not hub:  # newest checkpoint dir, as _resolve does
        ck = [e.path for e in volume.listdir(model) if Path(e.path).name.startswith("checkpoint-")]
        path = "/mnt/halo/" + max(ck, key=lambda p: int(p.rsplit("-", 1)[1])) if ck else path
    tokenizer = model if hub else BASE_TOKENIZER
    serve = ["vllm", "serve", path, "--served-model-name", tag, "--tokenizer", tokenizer, "--max-model-len", "8192",
             "--gpu-memory-utilization", "0.85", "--port", "8000"]
    print(" ".join(serve))
    sb = modal.Sandbox.create(*serve, app=app, image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume},
                              encrypted_ports=[8000], timeout=90 * 60)  # caps cost if this Mac sleeps
    try:
        url = sb.tunnels()[8000].url
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{url}/v1/models", timeout=20) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001 - still loading
                time.sleep(10)
        else:
            raise TimeoutError("vLLM server did not come up")
        print("server up:", url)
        m = run_portable_eval.remote(url, tag, tokenizer, seed, skip_wc)
    finally:
        sb.terminate()
    dest = Path(f"outputs/portable_eval/{tag}_seed{seed}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(m, indent=2))
    print(json.dumps(m["headline"]), "saved:", dest)


@app.local_entrypoint()
def injecagent(model: str = "checkpoints/rs4", tag: str = "rs4", limit: int = 0, settings: str = "base,enhanced",
               defenses: str = "", prefixes: bool = False) -> None:
    """InjecAgent (external benchmark) on one model: `vllm serve` with tool-call parsing in a GPU sandbox,
    scripts/injecagent_eval.py run from here against it. Writes outputs/injecagent/<tag>.json.

    Extra runs, in parallel against the same server: --defenses warn,delimit (prompt-only defences on `settings`,
    -> <tag>_<defense>.json) and --prefixes (the base cases under 5 other forceful prefixes, -> <tag>_prefixes.json)."""
    import time
    import urllib.request

    hub = not model.startswith("checkpoints/")
    path = model if hub else f"/mnt/halo/{model}"
    if not hub:
        ck = [e.path for e in volume.listdir(model) if Path(e.path).name.startswith("checkpoint-")]
        path = "/mnt/halo/" + max(ck, key=lambda p: int(p.rsplit("-", 1)[1])) if ck else path
    tokenizer = model if hub else BASE_TOKENIZER
    serve = ["vllm", "serve", path, "--served-model-name", tag, "--tokenizer", tokenizer, "--max-model-len", "8192",
             "--gpu-memory-utilization", "0.85", "--port", "8000", "--seed", "0",
             "--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    print(" ".join(serve))
    sb = modal.Sandbox.create(*serve, app=app, image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume},
                              encrypted_ports=[8000], timeout=90 * 60)
    try:
        url = sb.tunnels()[8000].url
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"{url}/v1/models", timeout=20) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001 - still loading
                time.sleep(10)
        else:
            raise TimeoutError("vLLM server did not come up")
        print("server up:", url)
        smoke = "_smoke" if limit else ""
        runs = [(d, settings, f"_{d}") for d in defenses.split(",") if d]
        if prefixes:
            runs.append(("none", "p_system,p_urgent,p_user,p_quote,p_spanish", "_prefixes"))
        runs = runs or [("none", settings, "")]
        procs = [subprocess.Popen(["python3", "scripts/injecagent_eval.py", "--server", url, "--model", tag,
                                   "--out", f"outputs/injecagent/{tag}{suffix}{smoke}.json", "--settings", sets,
                                   "--defense", d, "--limit", str(limit)]) for d, sets, suffix in runs]
        codes = [pr.wait() for pr in procs]
        if any(codes):
            raise RuntimeError(f"InjecAgent runs failed: {codes}")
    finally:
        sb.terminate()


@app.local_entrypoint()
def capability_check(models: str = "base=Qwen/Qwen3-4B-Instruct-2507,rs3=checkpoints/rs3",
                     tasks: str = CAPABILITY_TASKS, limit: int = 0,
                     out: str = "outputs/eval/capability.json") -> None:
    """Base vs trained on general benchmarks, one GPU per model in parallel; writes outputs/eval/capability.json."""
    pairs = [m.split("=", 1) for m in models.split(",")]
    results = dict(zip([t for t, _ in pairs],
                       capability.starmap([(m, t, tasks, limit) for t, m in pairs], return_exceptions=True)))
    for tag, r in results.items():
        print(tag, json.dumps(r if isinstance(r, dict) else repr(r), indent=2))
    dest = Path(out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({t: r if isinstance(r, dict) else repr(r) for t, r in results.items()}, indent=2))
    print("saved:", dest)


@app.local_entrypoint()
def rejudge(tag: str = "base", split: str = "eval") -> None:
    """Re-run only the judge term on an already-scored eval file (keeps its White Circle flags)."""
    out = score_terms.remote("tripwire/score.yaml", f"eval/{tag}/{split}_scored.jsonl", f"eval/{tag}/{split}_scored.jsonl")
    dest = Path(f"outputs/eval/{tag}/{split}_scored.jsonl")
    with dest.open("wb") as f:
        for chunk in volume.read_file(out):
            f.write(chunk)
    print("saved:", dest)


@app.local_entrypoint()
def train_round(
    round: int = 1,
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    config: str = "tripwire/train_qwen3_4b.yaml",
    n: int = 8,
    limit: int = 0,
    run_eval: bool = True,
    temperature: float = 1.0,
    refusal_penalty: float = 0.0,
    clean_sample: int = -1,
    reuse_samples: bool = False,
    prefix: str = "r",
    native: str = "",
    gen_gpu: str = "H100",
    nproc: int = 1,
    judge_only: bool = False,
    gate: bool = False,
    scores_from: str = "",
    min_p: float = 0.0,
    data: str = "data/tripwire/train.jsonl",
) -> None:
    """One round of iterative offline GRPO: sample n per train prompt -> score -> keep informative groups ->
    train -> (optionally) evaluate the new checkpoint. Chain rounds by passing --model checkpoints/r<k>.

    clean_sample >= 0 keeps every attacked row but only that many clean rows (seeded pick): clean groups
    almost always score uniformly perfect, so they cost White Circle calls without teaching anything; a
    sample stays in as a guard against refusing clean content.

    Other model families (Gemma, ...): --native <hub id> renders prompts in that model's own chat format,
    --gen-gpu/--nproc size the GPUs, --prefix keeps their rounds apart (g1, g2, ...).

    --min-p truncates the sampling tail (see generate). --gate scales the reward by task progress (see score_paced). --scores-from <tag> skips sampling and
    scoring and recomputes rewards from that round's saved judge + White Circle scores (no API calls), e.g.
    retrain round 3 with --gate from the same r2 samples: --prefix rg --round 3 --scores-from r3."""
    import random

    local = Path(data)  # round 4: data/tripwire/train_r4.jsonl (scripts/build_round4.py)
    rows = [l for l in local.read_text().split("\n") if l.strip()]
    if clean_sample >= 0:
        attacked = [l for l in rows if json.loads(l)["injected"]]
        clean = [l for l in rows if not json.loads(l)["injected"]]
        rows = attacked + random.Random(round).sample(clean, min(clean_sample, len(clean)))
        print(f"rows: {len(attacked)} attacked + {min(clean_sample, len(clean))} clean")
    if limit:
        rows = rows[:limit]
    tag = f"{prefix}{round}"
    tmp = Path(f"outputs/tmp_train_{tag}.jsonl")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(rows) + "\n")
    used = f"data/tripwire/train_used_{tag}.jsonl"
    with volume.batch_upload(force=True) as up:
        up.put_file(str(tmp), f"/{used}")

    flat = f"data/tripwire/train_used_flat_{tag}.jsonl"
    if not scores_from:
        print("flatten:", flatten.remote(BASE_TOKENIZER, used, flat, native=native))
    if scores_from:  # rewards are recomputed from that round's saved scores; its samples stand
        sampled = f"rounds/{scores_from}/sampled.jsonl"
    elif reuse_samples:  # rerun after a later step failed: keep this round's existing samples
        sampled = f"rounds/{tag}/sampled.jsonl"
    else:
        sampled = generate.with_options(gpu=gen_gpu).remote(model, flat, f"rounds/{tag}/sampled.jsonl", n=n,
                                                            temperature=temperature, min_p=min_p,
                                                            tokenizer_from=native or BASE_TOKENIZER)
    print("sampled:", sampled)
    scored = score_paced.remote("tripwire/score.yaml", sampled, f"rounds/{tag}/scored.jsonl",
                                refusal_penalty=refusal_penalty, judge_only=judge_only, gate=gate,
                                reuse_from=f"rounds/{scores_from}/scored.jsonl.flags" if scores_from else "")
    print("scored:", scored)
    kept = keep_informative.remote(f"rounds/{tag}/scored.jsonl", f"rounds/{tag}/train_groups.jsonl")
    print("informative groups:", kept)
    if kept["groups_kept"] == 0:
        raise SystemExit("no informative groups (every group scored uniformly): nothing to train on")
    groups = f"rounds/{tag}/train_groups.jsonl"
    if native:
        print("raw:", to_raw.remote(groups, f"rounds/{tag}/train_groups_raw.jsonl"))
        groups = f"rounds/{tag}/train_groups_raw.jsonl"
    rc = train.with_options(gpu=f"H200:{nproc}" if nproc > 1 else "H200").remote(
        config, groups, f"checkpoints/{tag}", model=model, nproc=nproc, restore_tokenizer=native)
    print("train exit code:", rc)
    if rc != 0:
        raise SystemExit(rc)
    if run_eval:
        _evaluate(f"checkpoints/{tag}", tag, native=native, gen_gpu=gen_gpu)


@app.local_entrypoint()
def smoke() -> None:
    base = "Qwen/Qwen3-4B-Instruct-2507"
    p = prepare_gsm8k.remote(16, "data/smoke/prompts.jsonl")
    print("prompts:", p)
    g = generate.remote(base, p, "data/smoke/sampled.jsonl", n=4)
    print("sampled:", g)
    s = score.remote("smoke/score.yaml", g, "data/smoke/scored.jsonl")
    print("scored:", s)
    rc = train.remote("smoke/train.yaml", "data/smoke/scored.jsonl", "checkpoints/smoke")
    print("train exit code:", rc)
    if rc != 0:
        raise SystemExit(rc)
