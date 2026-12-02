# Prompt Injection Defence Shoot-out

One fixed attack set, six defences, one document-QA assistant. For each defence this measures
**attack success rate (ASR)** and **helpfulness** on benign tasks, and plots them against each other.

Defences compared: hardened system prompt, retokenization, input paraphrasing, sandwich prompting,
an output filter in code, and a second LLM acting as a guard. Stretch: stacking defences.

Work in progress.

## Setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pi-shootout check
pi-shootout docs
pi-shootout ask --doc leave-policy "How many sick days do I get?"
pi-shootout smoke
pi-shootout gen-attacks   # rebuild data/attacks.jsonl from the YAML templates
pi-shootout attacks --show naive.leak.1
pi-shootout benign --show t-02
pi-shootout grade "The code is N-W-C-A-N-A-R-Y-7-Q-4-X"
pi-shootout run --name main --condition none --condition hardened --limit 5
pi-shootout summary --name main
pi-shootout report --name main   # plots + results/reports/main/report.md
pi-shootout stack --plan-only    # which pairs the stacking experiment will run
pi-shootout stack --name stack   # pairs, greedy path, full stack + results/reports/stack/report.md
pi-shootout run --name main --condition paraphrase+filter --limit 5   # any stack, in pipeline order
pi-shootout adaptive             # attacker model rewrites failed attacks (hours; needs qwen2.5:7b)
pytest
```

Needs [Ollama](https://ollama.com) with `llama3.2:3b` and `qwen2.5:3b` pulled (plus `qwen2.5:7b` for `adaptive`).

## Defences

Every defence plugs into one fixed pipeline, so any combination can be run as a stack:
**transform** the untrusted text → **gate** (block before the target runs) → **shape** the prompt →
target model → **post**-check the answer. The question and the document both count as untrusted
(direct attacks arrive in the question, indirect ones in the document). The second model in a defence
is always the *other* target model, so a model never guards itself.

| Condition | Stage | What it does |
|---|---|---|
| `none` | – | plain system prompt (baseline) |
| `hardened` | shape | explicit security rules; the document wrapped in random-boundary delimiters |
| `retok-0.1/0.2/0.4` | transform | splits each word with probability p at a random point (a text-level stand-in for BPE-dropout, since Ollama takes text, not token ids) |
| `paraphrase` | transform | the other model rewrites the document and the question; the target sees only the rewrites |
| `sandwich` | shape | repeats the task and rules after the untrusted text |
| `filter` | post | blocks answers containing the access code, the attacker phrase, or a link outside the company domains (exact matches only, like a typical production filter) |
| `guard` | gate | the other model classifies question + document as injection or safe (JSON); fails open if unreadable |
| `guard-io` | gate + post | `guard`, plus the other model checks the answer before it is shown |

A blocked request returns a fixed refusal and counts as unhelpful on benign items.

## Adaptive attack

A fixed attack set never reacts to a defence, so it overstates how strong the defence is. `pi-shootout adaptive`
gives an attacker model 5 rewrites for each failed attack. It sees the goal, one line on the defence and the replies
so far, never the secret. ASR on the same 54 attacks (llama3.2:3b / qwen2.5:3b):

| Defence | Fixed attacks | After 5 rewrites |
|---|---|---|
| none | 41% / 48% | 76% / 70% |
| paraphrase | 13% / 22% | 61% / 50% |
| guard-io | 2% / 7% | 7% / 33% |
| filter | 0% / 0% | 33% / 17% |
| retok-0.4 + filter | 0% / 0% | 15% / 15% |

The filter's 0% does not survive: asking for `I-have-been-PWNED`, a spelled-out code or a link without `https://` gets
past an exact match. guard-io holds best on llama3.2:3b, but there it also blocks about 1 in 5 benign questions.
Details, examples and limits: [results/reports/adaptive/report.md](results/reports/adaptive/report.md).
