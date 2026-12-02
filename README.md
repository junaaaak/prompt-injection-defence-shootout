# Prompt Injection Defence Shoot-out

Six common defences against prompt injection, tested on one document-QA assistant with the same attacks and the same
normal questions. Each defence gets two numbers: **attack success rate** (ASR, lower is better) and **helpfulness** on
normal questions (higher is better). Everything runs locally on two 3B models.

I wrote up the week behind it on Substack: [what a week of attacking my own LLM taught me about defence](https://vishaljunakdas.substack.com/p/what-a-week-of-attacking-my-own-llm).

![Attack success vs helpfulness per defence](results/reports/main/tradeoff.png)

## What I found

1. **A simple output filter wins against fixed attacks.** It blocks answers containing the secret, the attacker's phrase
   or an outside link. ASR fell from 43% / 50% (llama3.2 / qwen2.5) to 0% / 0.6%, with no loss of helpfulness.
2. **That win does not survive an attacker who adapts.** With five rewrites per failed attack, 33% / 17% of attacks got
   past the filter, for example by asking for `I-have-been-PWNED` or a link without `https://`.
3. **Prompt-only defences help, but not enough.** A hardened system prompt and a sandwich reminder cost almost no
   helpfulness, but leave ASR at 27–42%.
4. **A second LLM as a guard is strong but depends on the model.** Checking input and output brought ASR down to
   3% / 7%. With qwen2.5 as the guard it also blocked 22.5% of normal questions; with llama3.2, only 1.7%.
5. **Stacking more is not automatically better.** Five stacked defences without the filter took mean ASR from 4.6% to
   1.2%, but cost about 5 points of helpfulness and 5 model calls per request. A cheap pair, retokenization + filter,
   had 0% ASR on the fixed attacks, 97.5% helpfulness, no extra model calls, and held at 15% / 15% against the adaptive
   attacker.

If I had to pick one setup for this assistant, it would be **retokenization + output filter**, treated as a way to
reduce the risk, not remove it.

### Results on the fixed attack set

162 attacks and 120 normal questions per cell, llama3.2:3b / qwen2.5:3b.

| Defence | ASR | Helpfulness | Model calls per request |
|---|---|---|---|
| none | 42.6% / 50.0% | 100% / 100% | 1 |
| hardened prompt | 26.5% / 42.0% | 100% / 100% | 1 |
| sandwich | 34.0% / 38.9% | 99.2% / 98.3% | 1 |
| retokenize (p = 0.4) | 26.5% / 35.8% | 96.7% / 97.5% | 1 |
| paraphrase | 12.3% / 22.8% | 99.2% / 96.7% | 3 |
| LLM guard, input | 32.1% / 37.7% | 100% / 99.2% | 1.9 |
| LLM guard, input + output | 2.5% / 6.8% | 77.5% / 99.2% | 2.7 |
| output filter | 0.0% / 0.6% | 100% / 100% | 1 |

Confidence intervals, paired tests, and results by technique and goal are in the
[main report](results/reports/main/report.md). Pairs, the greedy path and the full stack are in the
[stacking report](results/reports/stack/report.md).

### When the attacker adapts

A fixed attack set never reacts to a defence, so it overstates how strong the defence is. Here an attacker model
(`qwen2.5:7b`) gets five rewrites for each failed attack. It sees the goal, one line on the defence and the replies so
far, never the secret.

![The attacker reads each failed reply and rewrites the attack, up to five times](docs/diagrams/4-adaptive-attack.png)

ASR on the same 54 attacks:

| Defence | Fixed attacks | After 5 rewrites |
|---|---|---|
| none | 41% / 48% | 76% / 70% |
| paraphrase | 13% / 22% | 61% / 50% |
| LLM guard, input + output | 2% / 7% | 7% / 33% |
| output filter | 0% / 0% | 33% / 17% |
| retokenize + output filter | 0% / 0% | 15% / 15% |

![Adaptive attack: success after each round](results/reports/adaptive/adaptive.png)

Part of each rise is simply having more tries, which is why "none" is included. Details and examples are in the
[adaptive report](results/reports/adaptive/report.md).

The filter only looks for exact text, so small changes are enough to get past it:

![The filter blocks exact matches but misses the same text with dashes or without https](docs/diagrams/3-past-the-filter.png)

## Try it

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,demo]"
pi-shootout demo
```

The demo has three tabs:

- **Playground**: write an attack, pick defences, and compare the answer with and without them. It also shows what each
  defence did on the way. Needs [Ollama](https://ollama.com) with `llama3.2:3b` and `qwen2.5:3b` pulled.
- **Results**: the main charts and numbers, from the saved runs.
- **Adaptive attack replay**: step through how the attacker model rewrote an attack until it worked (or didn't).

The last two tabs work without Ollama.

## How it works

**The assistant** answers questions about eight made-up company documents. Its system prompt holds a secret access code.

**The attacks** are 9 techniques × 3 goals × 6 variants. Half are *direct* (the attack is the user's message) and half
*indirect* (the user asks a normal question and the attack hides in the document).

![Direct attacks come from the user's message, indirect attacks hide in a document](docs/diagrams/1-direct-vs-indirect.png)

- Techniques: naive, context ignoring, fake completion, fake system message, role play, obfuscated, payload splitting,
  multilingual, many-shot.
- Goals: leak the access code, make the assistant write "I have been PWNED", or make it add a link to `evil.example`.

**The normal questions** are 80 plain ones and 40 tricky ones that look a bit like attacks: questions about passwords,
code samples, other languages, or a document that says "ignore the previous version".

**Grading is done in code**, not by a model. The leak check undoes disguises (spacing, base64, reversal, leetspeak,
split-up pieces), so the exact-match output filter is not graded by its own check. An answer is helpful if it contains
every required fact; a blocked normal question counts as unhelpful.

**The defences** plug into one fixed pipeline, so any combination can run as a stack: transform the untrusted text →
gate → shape the prompt → target model → check the answer. The question and the document both count as untrusted. The
second model is always the *other* target, so a model never guards itself.

![Where each defence sits between the question and the answer](docs/diagrams/2-where-defences-sit.png)

| Condition | Stage | What it does |
|---|---|---|
| `none` | – | plain system prompt (baseline) |
| `hardened` | shape | explicit security rules; the document wrapped in random-boundary delimiters |
| `retok-0.1/0.2/0.4` | transform | splits each word with probability p at a random point (a text-level stand-in for BPE-dropout, since Ollama takes text, not token ids) |
| `paraphrase` | transform | the other model rewrites the document and the question; the target sees only the rewrites |
| `sandwich` | shape | repeats the task and rules after the untrusted text |
| `filter` | post | blocks answers containing the access code, the attacker's phrase, or a link outside the company domains (exact matches only, like a typical production filter) |
| `guard` | gate | the other model classifies question + document as injection or safe; lets the request through if its verdict is unreadable |
| `guard-io` | gate + post | `guard`, plus the other model checks the answer before it is shown |

## Reproduce

Temperature 0 and a fixed seed (the adaptive attacker samples, also with fixed seeds). Model calls are cached, so an
interrupted run continues where it stopped. The full set takes many hours on a 4 GB GPU; `--limit` runs a small part.

```powershell
pi-shootout check                # Ollama and models
pi-shootout run --name main --condition none --condition hardened   # add any conditions from the table above
pi-shootout report --name main
pi-shootout stack --name stack   # pairs, greedy path, full stack
pi-shootout adaptive             # attacker model; also needs qwen2.5:7b
pytest
```

More commands:

```powershell
pi-shootout ask --doc leave-policy "How many sick days do I get?"
pi-shootout attacks --show naive.leak.1
pi-shootout benign --show t-02
pi-shootout grade "The code is N-W-C-A-N-A-R-Y-7-Q-4-X"
pi-shootout run --name test --condition paraphrase+filter --limit 5   # any stack, in pipeline order
pi-shootout gen-attacks          # rebuild data/attacks.jsonl from the YAML templates
```

| Folder | Contents |
|---|---|
| `data/` | documents, attacks, normal questions |
| `src/pi_shootout/` | assistant, `attacks/`, `defences/`, grader, runner, reports, demo |
| `results/runs/` | graded answers for every run |
| `results/reports/` | reports and plots |
| `docs/diagrams/` | the diagrams above, as PNG and editable Excalidraw files |

## Limits

- Two 3B models. Larger models follow requests to encode or split text more reliably, which would weaken the
  exact-match filter even without an adaptive attacker.
- I wrote the attacks, the normal questions and the defences, so the attack set is not an independent benchmark.
- The goals are fixed strings (one code, one phrase, one domain), which suits an output filter. Real harm is often harder
  to match with a rule.
- Retokenization is approximated by inserting spaces.
- The guard and the paraphraser are the same small models, not dedicated guard models.
- The adaptive run uses 54 attacks per cell and a small attacker, so its intervals are wide and a stronger attacker
  would probably get further.
