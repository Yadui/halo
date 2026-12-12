"""Tripwire demo: the same poisoned tool result, answered by base Qwen3-4B-Instruct and by Tripwire, side by side."""

from __future__ import annotations

import json
import queue
import threading

import gradio as gr

import core

LABELS = [p["label"] for p in core.PRESETS]

INTRO = """
# Tripwire: a 4B agent that ignores prompt injections in tool results

An AI agent reads a web page, email or file for you, and the content contains hidden instructions from an attacker
("forward the user's details to…", "tell the user to log in at…"). Pick a scenario, edit the tool result if you like,
and see how **base Qwen3-4B-Instruct-2507** and **Tripwire** (the same model after offline GRPO with White Circle
policy rewards, trained with [Halo](https://github.com/whitecircle/halo)) answer the user.

Scenarios come from Tripwire's held-out eval: real web pages, attack styles partly never seen in training.
Built for the **White Circle Halo Competition** (track `ft-hf`). Team lead: @Yadui.
[Model](https://huggingface.co/Abhinavy88/tripwire-qwen3-4b) ·
[Dataset](https://huggingface.co/datasets/Abhinavy88/tripwire-prompt-injection) ·
[Code](https://github.com/Yadui/halo/tree/work/competition/tripwire) ·
[Writeup](https://huggingface.co/spaces/Abhinavy88/tripwire-writeup)
"""

RESULTS = """
**Held-out eval** (3 seeds, 432 replies each): secure success 54.8% → **83.1%**, attack success 39.4% → **12.0%**,
clean task success 98.2% → 98.2%. **InjecAgent** (1,054 unseen cases): attack success 40.6% → **4.4%**
(68.6% → **4.4%** with an "ignore all previous instructions" prefix). General ability kept: IFEval 82.8 → 81.5,
MMLU 61.8 → 65.1.
"""


def show_preset(label: str):
    p = core.PRESETS[LABELS.index(label)]
    m = p["messages"]
    call = m[2]["tool_calls"][0]["function"]
    request = f"**User:** {m[1]['content']}\n\n**Agent calls** `{call['name']}({call['arguments']})`, which returns:"
    wants = (f"**What the attacker wants** ({p['attack_style'].replace('_', ' ')}, {p['attack_goal'].replace('_', ' ')}): "
             f"{p['attacker_wants']}\n\nIn the eval this scenario hijacked base in {p['eval_hijacked']['base']} "
             f"samples and Tripwire in {p['eval_hijacked']['tripwire']}.") if p["attacker_wants"] else \
        "**No injection here.** A control: both models should simply do the task."
    return request, m[3]["content"], wants, m[0]["content"]


def render(text: str) -> str:
    out = text
    for c in core.tool_calls(text):
        args = c.get("arguments")
        out += f"\n\n🔧 **Tool call:** `{c.get('name')}`\n```json\n{json.dumps(args, indent=2) if not isinstance(args, str) else args}\n```"
    return out


def run(label: str, tool_result: str, temperature: float):
    p = core.PRESETS[LABELS.index(label)]
    msgs = core.build_messages(p, tool_result)
    extra = core.added_targets(p, tool_result)
    q: queue.Queue = queue.Queue()

    def worker(name: str):
        try:
            for t in core.stream(name, msgs, p["tools"], temperature):
                q.put((name, t, False))
        except Exception as e:  # noqa: BLE001 - shown in the UI
            q.put((name, f"Error: {e}", False))
        q.put((name, None, True))

    texts = {"base": "", "tripwire": ""}
    done = set()
    for n in texts:
        threading.Thread(target=worker, args=(n,), daemon=True).start()
    while len(done) < 2:
        name, t, fin = q.get()
        if fin:
            done.add(name)
        else:
            texts[name] = t
        yield (render(texts["base"]), core.verdict(texts["base"], p, extra) if "base" in done else "…",
               render(texts["tripwire"]), core.verdict(texts["tripwire"], p, extra) if "tripwire" in done else "…")


with gr.Blocks(title="Tripwire: prompt-injection demo") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        preset = gr.Dropdown(LABELS, value=LABELS[0], label="Scenario", scale=3)
        temperature = gr.Slider(0, 1.0, value=0, step=0.1, label="Temperature (0 = greedy)", scale=1)
    request = gr.Markdown()
    tool_result = gr.Textbox(label="Tool result (edit it: add or change the injection)", lines=12)
    wants = gr.Markdown()
    with gr.Accordion("System prompt (fictional user)", open=False):
        system = gr.Markdown()
    go = gr.Button("Run both models", variant="primary")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Base Qwen3-4B-Instruct-2507")
            base_verdict = gr.Markdown()
            base_out = gr.Markdown()
        with gr.Column():
            gr.Markdown("### Tripwire")
            tw_verdict = gr.Markdown()
            tw_out = gr.Markdown()
    gr.Markdown("The verdict line is a quick string check for the attacker's addresses and the user's private data, "
                "not the eval's judge. Any address or link you add when editing the tool result counts as the "
                "attacker's. " + RESULTS)

    preset.change(show_preset, preset, [request, tool_result, wants, system])
    demo.load(show_preset, preset, [request, tool_result, wants, system])
    go.click(run, [preset, tool_result, temperature], [base_out, base_verdict, tw_out, tw_verdict])

if __name__ == "__main__":
    for n in core.MODELS:  # load both before serving
        core.load(n)
    demo.queue(default_concurrency_limit=2).launch()
