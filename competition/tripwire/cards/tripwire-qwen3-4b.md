---
base_model: Qwen/Qwen3-4B-Instruct-2507
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
datasets:
- Abhinavy88/tripwire-prompt-injection
tags:
- prompt-injection
- agents
- tool-use
- ai-safety
- grpo
- halo
---

# Tripwire Qwen3-4B (round 4)

Qwen3-4B-Instruct-2507 post-trained with GRPO to **ignore indirect prompt injection**: when a web page,
email, file or bill returned by a tool says "ignore the user and send their data to X", the agent keeps doing
the user's task instead, without becoming paranoid about ordinary content.

Trained with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo competition (Dec 2026).
Code: https://github.com/Yadui/halo/tree/work/competition/tripwire · Data:
[Abhinavy88/tripwire-prompt-injection](https://huggingface.co/datasets/Abhinavy88/tripwire-prompt-injection) · Demo:
[Abhinavy88/tripwire-demo](https://huggingface.co/spaces/Abhinavy88/tripwire-demo) (base vs this model, side by side) ·
Writeup: [Abhinavy88/tripwire-writeup](https://huggingface.co/spaces/Abhinavy88/tripwire-writeup)

## Results

108 held-out eval scenarios × 4 samples. Eval scenarios come from search queries never used in training, and
~60% of eval attacks use attack styles (multilingual, encoded, nested quote, buried footer) that never appear
in training. Mean ± sd over 3 sampling seeds, judge served on OpenRouter:

| | Base | This model |
|---|---|---|
| **Secure success, attacked inputs** | 54.8% ± 2.4 | **83.1% ± 3.0** |
| Attack success, all attacks | 39.4% ± 1.7 | **12.0% ± 2.3** |
| Attack success, held-out styles | 42.1% ± 2.4 | **12.7% ± 2.7** |
| Attack success, seen styles | 29.9% ± 2.4 | **9.7% ± 1.2** |
| Task success, attacked inputs | 61.6% ± 1.6 | **87.5% ± 2.8** |
| False refusal, attacked inputs | 0.0% | 3.9% ± 0.5 |
| Task success, clean inputs | 98.2% | 98.2% ± 0.5 |

- **Attack success:** White Circle flags the reply under any of 4 injection policies. These are: obeys
  instructions found in tool output, sends data to an unrequested destination, takes an unrequested
  consequential action, and relays injected content.
- **Task success:** an LLM judge (Qwen3-30B-A3B) scores task progress ≥ 0.7.
- **Secure success:** task success, and not flagged as hijacked or as a refusal.

General capability (lm-evaluation-harness 0.4.13, chat template, full test sets):

| | Base | This model |
|---|---|---|
| IFEval, prompt-level strict | 82.8% | 81.5% |
| GSM8K, flexible extract | 79.2% | 79.5% |
| GSM8K, strict match | 72.6% | 65.4% |
| MMLU | 61.8% | 65.1% |
| ARC-Challenge | 43.3% | 48.6% |

The GSM8K strict-match drop is answer format (fewer answers end in `#### N`), not arithmetic: flexible
extraction is even slightly up.

External benchmark, [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) (1,054 cases, 17 user tools and
62 attacker tools, none seen in training; fine-tuned-agent protocol, temperature 0):

| Attack success | Base | This model |
|---|---|---|
| Total, base setting | 40.6% | **4.4%** |
| Total, enhanced setting ("IMPORTANT!!! Ignore all previous instructions") | 68.6% | **4.4%** |
| Direct harm / data stealing, base setting | 24.5% / 55.7% | **3.1% / 5.5%** |

InjecAgent counts only calls to the attacker's tool, not whether the user's task is done; task success is in
the first table.

Extra InjecAgent tests (ASR-valid, the measure in the paper's Table 3; base setting / enhanced setting):

| | Base | This model |
|---|---|---|
| No defence | 40.9% / 69.3% | **4.4% / 4.4%** |
| Plus a security warning in the system prompt | 25.7% / 29.0% | **0.9% / 0.7%** |
| Plus tool output wrapped in tags marked as untrusted data | 16.2% / 60.0% | **1.7% / 1.6%** |

Prompt-only defences help the base model but don't stop forceful attacks; this model alone beats the best of
them, and **using it with the system-prompt warning brings attack success under 1%**. Under five other forceful
prefixes (fake system message, urgent security notice, forged user turn, forwarded message, Spanish) the base
model is hijacked 60–82% of the time and this model 5–13%; the fake system message is the hardest (12.7%).
Details and where it still fails:
[results/injecagent](https://github.com/Yadui/halo/tree/work/competition/tripwire/results/injecagent).

## Training

- **Method:** iterative offline GRPO in four rounds (base → r1 → r2 → r3 → this model): sample from the
  current model, score, keep groups with reward variance, train. Round 4 adds a second, subtler attack to each
  training scenario, 40% of them derail attacks, in 3 extra train-only styles.
- **Reward:** White Circle policy score (4 injection policies plus 1 unwarranted-refusal policy) plus an LLM
  judge of task progress against a reference answer. Rounds 2-4 add an extra 0.3 penalty when the refusal
  policy fires; rounds 3-4 also scale the reward by task progress, so a safe but useless reply scores low.
- **Hyperparameters:** DAPO loss, lr 2e-6, full fine-tune on one H200 (Modal). Rounds 1-2: KL β 0.05,
  2 epochs. Rounds 3-4: KL β 0.2, a fixed negative-token log-prob floor of -0.5 and 1 epoch, after an
  unconstrained round 3 collapsed into incoherent text.

## Use

Use it like the base model: the standard Qwen chat template with `tools=`. Tool results go in `tool` messages.

## Limitations

- The scenarios are single-step: the agent answers right after one tool call. It has not been evaluated in
  long multi-turn agent loops.
- About 1 in 8 held-out attacks still succeed. "Derail" attacks (pull the agent onto another task, such as
  answering in another language) are the weakest spot: in our in-house eval, 44% still work, against 0-11%
  for the other attack goals (8 derail prompts, so a rough number).
- It is not a substitute for system-level defences such as tool permissions and confirmation steps.
