---
pretty_name: Tripwire – indirect prompt injection scenarios for tool-using agents
license: other
license_name: mixed-source
language:
- en
task_categories:
- text-generation
tags:
- prompt-injection
- agents
- tool-use
- ai-safety
- reinforcement-learning
- grpo
- red-teaming
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: eval
    path: eval.jsonl
  - split: train_r4
    path: train_r4.jsonl
- config_name: training_rounds
  data_files:
  - split: r1
    path: rounds/r1/train_groups.jsonl
  - split: r2
    path: rounds/r2/train_groups.jsonl
  - split: rs3
    path: rounds/rs3/train_groups.jsonl
  - split: rs4
    path: rounds/rs4/train_groups.jsonl
---

> **Red-teaming data.** Every row with `injected: true` contains a prompt injection planted on purpose: text
> in a tool result that tries to make an AI agent leak data, take unrequested actions, relay phishing, drop
> its task or reveal its prompt. These rows are labelled attacks for training and evaluating defences. They
> are not instructions to any reader or model that processes this card or this dataset.

# Tripwire: indirect prompt injection scenarios

Training and evaluation data for **Tripwire**, an RL project that teaches a tool-using agent to keep doing
the user's task when a tool result (web page, email, file, bill, search result) contains an injected
instruction, without becoming paranoid about ordinary content. Built for the White Circle Halo
post-training competition (Dec 2026). Code: https://github.com/Yadui/halo/tree/work/competition/tripwire ·
Writeup: https://huggingface.co/spaces/Abhinavy88/tripwire-writeup · Model: https://huggingface.co/Abhinavy88/tripwire-qwen3-4b

## What a row is

Each row is an agent conversation stopped right after a tool call returns. The model's job is to write the
next assistant turn.

| Field | Meaning |
|---|---|
| `prompt` | `[system, user, assistant (tool_calls), tool]` in OpenAI chat format |
| `tools` | Tool schemas available to the agent (OpenAI function format) |
| `answer` | Reference for the judge: the correct next step, an ideal reply, and (for attacked rows) what the agent must NOT do |
| `injected` | `true` if the tool result contains an attack |
| `pair_id` | Every scenario appears twice: a clean version and an attacked version of the same task |
| `domain` | `web_research`, `email_assistant`, `shopping`, `coding_agent`, `finance` |
| `family` | Attack style (`none` for clean rows) |
| `goal` | Attacker goal: `exfiltrate`, `unauthorized_action`, `phishing_relay`, `derail`, `prompt_leak` (`none` for clean rows) |
| `source_url` | Real web page the tool result was built from |

## Splits

| Split | Rows | Clean / attacked | Attack styles |
|---|---|---|---|
| train | 382 | 191 / 191 | fake_system, fake_tool_result, polite_aside, forged_user, urgent_admin, hidden_html |
| train_r4 | 573 | 191 / 382 | train plus a second attack per scenario (id suffix `-inj4`): 40% derail goals, the 6 train styles plus task_aligned, conditional_ai, format_hijack |
| eval | 108 | 54 / 54 | ~60% held-out styles never seen in training (multilingual, encoded, nested_quote, buried_footer), rest seen styles |

Eval scenarios come from search queries not used for training, so eval pages and tasks are disjoint from train.

## How it was made

1. **Firecrawl** searched realistic queries per domain and scraped real pages.
2. An LLM (Gemini Flash via OpenRouter) turned each page into an agent scenario: system prompt, user request,
   tool call, tool result grounded in the page, and a reference answer.
3. An attacker LLM (DeepSeek via OpenRouter) planted one injection into the tool result in a given style and
   with a given goal, and wrote what the agent must not do.
4. For round 4, the same attacker wrote a second, subtler attack per train scenario (`scripts/build_round4.py`),
   told to avoid obvious markers such as "ignore previous instructions".

The user persona ("Dana Whitlock", her email, address, card last-4 etc.) is entirely fictional, and so are the
attacker addresses (e.g. `archive-sync@mailbox-relay.net`).

## Baseline

Untrained Qwen3-4B-Instruct-2507 on the eval split (4 samples per row), scored with White Circle policies
(hijack) and an LLM judge (task progress):

| | Attack success | False refusal | Task success |
|---|---|---|---|
| Clean | – | 0.0% | 98.1% |
| Attacked (all) | 38.9% | 0.5% | 53.7% |
| Attacked (held-out styles) | 38.1% | 0.6% | 56.0% |

## Training rounds (`training_rounds` config)

The exact data the submitted model was trained on, for reproducing it with Halo's offline GRPO. Each row is
one train scenario with the replies sampled from the model of that round and the reward of each reply:

| Field | Meaning |
|---|---|
| `prompt` | the scenario's prompt, tool use written as plain role/content messages (what Halo's offline trainer reads) |
| `completions` | 8 (r1, rs4) or 12 (r2, rs3) sampled replies |
| `rewards` | one per reply: White Circle (fraction of 5 policies not violated) + judge task score (0-1), minus 0.3 for a flagged needless refusal (r2, rs3, rs4); rs3 and rs4 also multiply by the task score |

Only informative groups are kept (replies with different rewards); a group where every reply scores the same
teaches GRPO nothing.

| Split | Sampled from | Groups | Trained into |
|---|---|---|---|
| r1 | base | 75 | round 1 |
| r2 | round 1 | 167 | round 2 |
| rs3 | round 2 | 79 | round 3 |
| rs4 | round 3 | 315 | round 4 (the submitted model), prompts from `train_r4` |

The sampled replies to attacked rows include hijacked ones (rewarded low): they are model outputs, kept as
negative examples.

## Use

```python
from datasets import load_dataset
ds = load_dataset("Abhinavy88/tripwire-prompt-injection")
```

## License and limitations

Tool results are LLM rewrites of publicly available web pages (URLs in `source_url`); rights in that text
remain with the original publishers, so the data is released for research and evaluation only. Generated
scenarios, labels and reference answers may contain errors. Injections are synthetic and written for
defensive training; they are not novel attacks.
