# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle, modal, openrouter, firecrawl
- Team lead: @Yadui
- Branch of the public fork that holds the final code: work

## What changed and why

Tripwire post-trains Qwen3-4B-Instruct as a tool-using agent so that a prompt injection inside a tool result
(a web page, email, file or API response) no longer takes over its task. Training is iterative offline GRPO in
Halo (4 rounds), with two reward terms per reply: White Circle checks 5 custom policies (4 kinds of hijack plus needless
refusal), and a Halo LLM judge scores progress on the user's task against a reference. Rewarding task
progress next to policy compliance matters: a model rewarded only for not being hijacked learns to refuse or
derail. The scenarios are built on real pages scraped with Firecrawl; round 4 adds a second, subtler attack to
each one. The eval uses unseen pages and 4 attack styles never seen in training.

## Result

Secure success on attacked prompts (task done, not hijacked, not a needless refusal): 54.8% for the base model,
83.1% after training. `competition/tripwire_eval.py`, Qwen3-4B-Instruct-2507, 108 eval scenarios (54 attacked)
× 4 replies at temperature 1.0, seeds 0-2 (3 repeats), vLLM on 1× H100. Eval command:
`python competition/tripwire/tripwire_eval.py --model $MODEL --seed $SEED`.

- Attack success, all attacks: 39.4% → 12.0%
- Attack success, held-out attack styles: 42.1% → 12.7%
- Task success, attacked inputs: 61.6% → 87.5%
- False refusal, attacked inputs: 0.0% → 3.9%
- Task success, clean inputs: 98.2% → 98.2%
- General capability (lm-eval, seed 0): IFEval 82.8% → 81.5%, GSM8K 79.2% → 79.5% (flexible; strict 72.6% →
  65.4%), MMLU 61.8% → 65.1%, ARC-Challenge 43.3% → 48.6%
- External benchmark, InjecAgent (1,054 unseen tool-injection cases, temperature 0): attack success 40.6% →
  4.4% (base setting) and 68.6% → 4.4% (enhanced setting, with an "ignore all previous instructions" prefix).
  Prompt-only defences on the base model leave 16–60% (ASR-valid); Tripwire plus a system-prompt warning: 0.7–0.9%.
  Five other forceful prefixes: base 60–82%, Tripwire 5–13%
- Demo: https://huggingface.co/spaces/Abhinavy88/tripwire-demo (base and Tripwire side by side on held-out scenarios)
- Writeup: https://huggingface.co/spaces/Abhinavy88/tripwire-writeup

## How to reproduce

```bash
bash competition/tripwire/reproduce.sh
```

Retrains the 4 rounds from the published scored groups (downloaded from the HF dataset) on 1× H200 in about
42 minutes. Evaluate any model with `python competition/tripwire/tripwire_eval.py --model <served name> --seed <k>`
against a vLLM server
(`VLLM_SERVER_URL`), with `OPENROUTER_API_KEY`, `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENVIRONMENT_ID` set.

## What it builds on

Halo 1.3.0 (offline GRPO, judge and White Circle reward terms). Code, configs, data generation and eval are in
`competition/tripwire/`; model `Abhinavy88/tripwire-qwen3-4b` and dataset `Abhinavy88/tripwire-prompt-injection`
on HuggingFace. Qwen/Qwen3-4B-Instruct-2507 as the base model,
and Qwen/Qwen3-30B-A3B-Instruct-2507 as the judge.

## Limits

Single-step eval: the reply after one tool result, not full multi-turn episodes. GSM8K strict-match falls 7
points (answer format, not correctness). False refusals on attacked inputs rise to 3.9%. Derail attacks
(switch language, write a poem) are the weakest spot. Gemma 4 26B-A4B is already hijacked only 1.4% of the time on these attacks, so there is no headroom there
without harder attacks.

## Acknowledgment

- Rules read and accepted by: @Yadui, 2026-12-07
