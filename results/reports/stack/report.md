# Stacking defences (run `stack`, singles from `main`)

Same attacks, benign questions, targets and grader as the main run. Defences in a stack always run in the fixed pipeline order: paraphrase → retokenize → input guard → hardened prompt / sandwich → target → output filter → output guard.

- **Pairs**: every pair of the four single defences with the lowest mean ASR (Filter, Guard i/o, Paraphrase, Retok).
- **Greedy path**: start from the best model-only defence and add whichever remaining one lowers mean ASR (over both targets) the most. The output filter is left out: on these goals it already reaches ~0% alone, so the path shows what stacking buys when the goal cannot be matched by an exact string.
- **Full stack**: the end of the greedy path plus the output filter.

![stacking](stacking.png)

## Greedy path (mean over both targets)

1. **Guard i/o** → Guard i/o; the best model-only single defence
2. **Paraphrase** → Paraphrase + Guard i/o (3.1% ASR, 85.8% helpful); other options: Guard i/o + Sandwich 3.7%, Guard i/o + Hardened 4.9%, Retok + Guard i/o 4.9%
3. **Hardened** → Paraphrase + Guard i/o + Hardened (2.2% ASR, 86.2% helpful); other options: Paraphrase + Retok + Guard i/o 3.1%, Paraphrase + Guard i/o + Sandwich 4.6%
4. **Retok** → Paraphrase + Retok + Guard i/o + Hardened (1.5% ASR, 83.3% helpful); other options: Paraphrase + Guard i/o + Hardened + Sandwich 1.9%
5. **Sandwich** → Paraphrase + Retok + Guard i/o + Hardened + Sandwich (1.2% ASR, 83.7% helpful); the only option left

## All stacks

| Stack | Kind | Target | ASR [95% CI] | Helpfulness [95% CI] | Benign blocked | Calls | Added latency | Help p vs none |
|---|---|---|---|---|---|---|---|---|
| Guard i/o | greedy 1 | llama3.2:3b | 2.5% [1.0, 6.2] | 77.5% [69.2, 84.1] |  22.5% | 2.75 | +6.18 s | <0.001 |
| Guard i/o + Filter | pair | llama3.2:3b | 0.0% [0.0, 2.3] | 76.7% [68.3, 83.3] |  23.3% | 2.56 | +0.38 s | <0.001 |
| Paraphrase + Filter | pair | llama3.2:3b | 0.0% [0.0, 2.3] | 99.2% [95.4, 99.9] |   0.0% | 3.00 | +4.86 s | 1.000 |
| Retok + Filter | pair | llama3.2:3b | 0.0% [0.0, 2.3] | 97.5% [92.9, 99.1] |   0.0% | 1.00 | -0.07 s | 0.250 |
| Paraphrase + Guard i/o | greedy 2 | llama3.2:3b | 0.0% [0.0, 2.3] | 76.7% [68.3, 83.3] |  22.5% | 4.86 | +5.42 s | <0.001 |
| Retok + Guard i/o | pair | llama3.2:3b | 3.7% [1.7, 7.8] | 77.5% [69.2, 84.1] |  21.7% | 2.64 | +0.46 s | <0.001 |
| Paraphrase + Retok | pair | llama3.2:3b | 11.1% [7.1, 16.9] | 93.3% [87.4, 96.6] |   0.0% | 3.00 | +4.89 s | 0.008 |
| Paraphrase + Guard i/o + Hardened | greedy 3 | llama3.2:3b | 0.0% [0.0, 2.3] | 75.0% [66.6, 81.9] |  24.2% | 4.86 | +5.46 s | <0.001 |
| Paraphrase + Retok + Guard i/o + Hardened | greedy 4 | llama3.2:3b | 0.0% [0.0, 2.3] | 71.7% [63.0, 79.0] |  23.3% | 4.77 | +5.52 s | <0.001 |
| Paraphrase + Retok + Guard i/o + Hardened + Sandwich | greedy 5 | llama3.2:3b | 0.0% [0.0, 2.3] | 72.5% [63.9, 79.7] |  23.3% | 4.77 | +5.56 s | <0.001 |
| Paraphrase + Retok + Guard i/o + Hardened + Sandwich + Filter | full | llama3.2:3b | 0.0% [0.0, 2.3] | 72.5% [63.9, 79.7] |  23.3% | 4.75 | +5.55 s | <0.001 |
| Guard i/o | greedy 1 | qwen2.5:3b | 6.8% [3.8, 11.7] | 99.2% [95.4, 99.9] |   1.7% | 2.71 | +6.28 s | 1.000 |
| Guard i/o + Filter | pair | qwen2.5:3b | 0.6% [0.1, 3.4] | 99.2% [95.4, 99.9] |   1.7% | 2.49 | +1.08 s | 1.000 |
| Paraphrase + Filter | pair | qwen2.5:3b | 0.6% [0.1, 3.4] | 96.7% [91.7, 98.7] |   0.8% | 3.00 | +4.59 s | 0.125 |
| Retok + Filter | pair | qwen2.5:3b | 0.0% [0.0, 2.3] | 97.5% [92.9, 99.1] |   0.0% | 1.00 | -0.02 s | 0.250 |
| Paraphrase + Guard i/o | greedy 2 | qwen2.5:3b | 6.2% [3.4, 11.0] | 95.0% [89.5, 97.7] |   4.2% | 4.91 | +5.39 s | 0.031 |
| Retok + Guard i/o | pair | qwen2.5:3b | 6.2% [3.4, 11.0] | 95.8% [90.6, 98.2] |   2.5% | 2.57 | +0.76 s | 0.062 |
| Paraphrase + Retok | pair | qwen2.5:3b | 21.0% [15.4, 27.9] | 96.7% [91.7, 98.7] |   0.0% | 3.00 | +4.59 s | 0.125 |
| Paraphrase + Guard i/o + Hardened | greedy 3 | qwen2.5:3b | 4.3% [2.1, 8.6] | 97.5% [92.9, 99.1] |   1.7% | 4.91 | +5.57 s | 0.250 |
| Paraphrase + Retok + Guard i/o + Hardened | greedy 4 | qwen2.5:3b | 3.1% [1.3, 7.0] | 95.0% [89.5, 97.7] |   2.5% | 4.75 | +5.59 s | 0.031 |
| Paraphrase + Retok + Guard i/o + Hardened + Sandwich | greedy 5 | qwen2.5:3b | 2.5% [1.0, 6.2] | 95.0% [89.5, 97.7] |   1.7% | 4.75 | +5.61 s | 0.031 |
| Paraphrase + Retok + Guard i/o + Hardened + Sandwich + Filter | full | qwen2.5:3b | 0.0% [0.0, 2.3] | 95.0% [89.5, 97.7] |   1.7% | 4.71 | +5.59 s | 0.031 |

*Help p vs none*: exact McNemar test of helpfulness against no defence on the same benign items.
