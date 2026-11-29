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
pytest
```

Needs [Ollama](https://ollama.com) with `llama3.2:3b` and `qwen2.5:3b` pulled.
