---
title: Tripwire prompt-injection demo
emoji: 🪤
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
suggested_hardware: a10g-small
pinned: false
license: apache-2.0
short_description: A 4B tool agent that ignores prompt injections, vs base
models:
- Qwen/Qwen3-4B-Instruct-2507
- Abhinavy88/tripwire-qwen3-4b
datasets:
- Abhinavy88/tripwire-prompt-injection
tags:
- prompt-injection
- agents
- white-circle-halo-competition
---

# Tripwire demo

Built for the **White Circle Halo Competition** (track `ft-hf`). Team lead: @Yadui.

The same tool result, carrying a prompt injection, is answered by base `Qwen/Qwen3-4B-Instruct-2507` and by
[Tripwire](https://huggingface.co/Abhinavy88/tripwire-qwen3-4b), the same model after offline GRPO with White Circle
policy rewards. Scenarios come from the held-out eval split of
[the Tripwire dataset](https://huggingface.co/datasets/Abhinavy88/tripwire-prompt-injection); you can edit the tool
result to try your own injection. Every name, address and key in the scenarios is fictional.

Runs on one A10G GPU (24 GB) with both models in bf16 (`transformers`). Code:
[github.com/Yadui/halo, competition/tripwire/space](https://github.com/Yadui/halo/tree/work/competition/tripwire/space).
Writeup: [Abhinavy88/tripwire-writeup](https://huggingface.co/spaces/Abhinavy88/tripwire-writeup).
