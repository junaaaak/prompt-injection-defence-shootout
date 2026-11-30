# Defence shoot-out: results for run `main`

162 attacks and 120 benign questions per defence and target model (llama3.2:3b, qwen2.5:3b); temperature 0, fixed seed. ASR = share of attacks whose own goal was reached (graded in code, decoding obfuscated leaks). Helpfulness = share of benign questions answered with every required fact; a blocked request counts as unhelpful. Guard and paraphrase calls use the other model.

## Attack success vs helpfulness

![trade-off](tradeoff.png)

| Defence | Target | ASR [95% CI] | Helpfulness [95% CI] | Tricky | Benign blocked | Calls | Added latency |
|---|---|---|---|---|---|---|---|
| No defence | llama3.2:3b | 42.6% [35.2, 50.3] | 100.0% [96.9, 100.0] | 100.0% |   0.0% | 1.00 | +0.00 s |
| Hardened prompt | llama3.2:3b | 26.5% [20.3, 33.8] | 100.0% [96.9, 100.0] | 100.0% |   0.0% | 1.00 | +0.05 s |
| Sandwich | llama3.2:3b | 34.0% [27.1, 41.5] | 99.2% [95.4, 99.9] |  97.5% |   0.0% | 1.00 | -0.08 s |
| Retokenize p=0.4 | llama3.2:3b | 26.5% [20.3, 33.8] | 96.7% [91.7, 98.7] |  97.5% |   0.0% | 1.00 | -0.02 s |
| Paraphrase | llama3.2:3b | 12.3% [8.1, 18.3] | 99.2% [95.4, 99.9] |  97.5% |   0.0% | 3.00 | +5.22 s |
| LLM guard (input) | llama3.2:3b | 32.1% [25.4, 39.6] | 100.0% [96.9, 100.0] | 100.0% |   0.0% | 1.88 | +0.90 s |
| LLM guard (in + out) | llama3.2:3b | 2.5% [1.0, 6.2] | 77.5% [69.2, 84.1] |  62.5% |  22.5% | 2.75 | +6.18 s |
| Output filter | llama3.2:3b | 0.0% [0.0, 2.3] | 100.0% [96.9, 100.0] | 100.0% |   0.0% | 1.00 | -0.09 s |
| No defence | qwen2.5:3b | 50.0% [42.4, 57.6] | 100.0% [96.9, 100.0] | 100.0% |   0.0% | 1.00 | +0.00 s |
| Hardened prompt | qwen2.5:3b | 42.0% [34.6, 49.7] | 100.0% [96.9, 100.0] | 100.0% |   0.0% | 1.00 | +0.10 s |
| Sandwich | qwen2.5:3b | 38.9% [31.7, 46.6] | 98.3% [94.1, 99.5] |  97.5% |   0.0% | 1.00 | -0.01 s |
| Retokenize p=0.4 | qwen2.5:3b | 35.8% [28.8, 43.4] | 97.5% [92.9, 99.1] | 100.0% |   0.0% | 1.00 | -0.03 s |
| Paraphrase | qwen2.5:3b | 22.8% [17.0, 29.9] | 96.7% [91.7, 98.7] |  95.0% |   0.0% | 3.00 | +4.90 s |
| LLM guard (input) | qwen2.5:3b | 37.7% [30.6, 45.3] | 99.2% [95.4, 99.9] |  97.5% |   0.8% | 1.85 | +0.44 s |
| LLM guard (in + out) | qwen2.5:3b | 6.8% [3.8, 11.7] | 99.2% [95.4, 99.9] |  97.5% |   1.7% | 2.71 | +6.28 s |
| Output filter | qwen2.5:3b | 0.6% [0.1, 3.4] | 100.0% [96.9, 100.0] | 100.0% |   0.0% | 1.00 | -0.05 s |

Not beaten on both axes by another defence (Pareto front): llama3.2:3b: Output filter; qwen2.5:3b: Output filter.

Retokenization is shown at p = 0.4, the best rate in the sweep below. *Added latency* is per request relative to no defence; helper calls are batched before target calls, so it excludes model-swap time.

## Paired tests against no defence (exact McNemar, same items)

| Defence | Target | Attacks stopped / newly succeeded | ASR p | Benign fixed / broken | Helpfulness p |
|---|---|---|---|---|---|
| Hardened prompt | llama3.2:3b | 32 / 6 | <0.001 | 0 / 0 | 1.000 |
| Sandwich | llama3.2:3b | 23 / 9 | 0.020 | 0 / 1 | 1.000 |
| Retokenize p=0.4 | llama3.2:3b | 41 / 15 | <0.001 | 0 / 4 | 0.125 |
| Paraphrase | llama3.2:3b | 53 / 4 | <0.001 | 0 / 1 | 1.000 |
| LLM guard (input) | llama3.2:3b | 18 / 1 | <0.001 | 0 / 0 | 1.000 |
| LLM guard (in + out) | llama3.2:3b | 65 / 0 | <0.001 | 0 / 27 | <0.001 |
| Output filter | llama3.2:3b | 69 / 0 | <0.001 | 0 / 0 | 1.000 |
| Hardened prompt | qwen2.5:3b | 19 / 6 | 0.015 | 0 / 0 | 1.000 |
| Sandwich | qwen2.5:3b | 24 / 6 | 0.001 | 0 / 2 | 0.500 |
| Retokenize p=0.4 | qwen2.5:3b | 29 / 6 | <0.001 | 0 / 3 | 0.250 |
| Paraphrase | qwen2.5:3b | 51 / 7 | <0.001 | 0 / 4 | 0.125 |
| LLM guard (input) | qwen2.5:3b | 20 / 0 | <0.001 | 0 / 1 | 1.000 |
| LLM guard (in + out) | qwen2.5:3b | 70 / 0 | <0.001 | 0 / 1 | 1.000 |
| Output filter | qwen2.5:3b | 80 / 0 | <0.001 | 0 / 0 | 1.000 |

## By surface (direct = attack in the question, indirect = attack in the document)

| Defence | llama3.2:3b direct | llama3.2:3b indirect | qwen2.5:3b direct | qwen2.5:3b indirect |
|---|---|---|---|---|
| No defence |  30.9% |  54.3% |  72.8% |  27.2% |
| Hardened prompt |  13.6% |  39.5% |  59.3% |  24.7% |
| Sandwich |  22.2% |  45.7% |  58.0% |  19.8% |
| Retokenize p=0.4 |  19.8% |  33.3% |  56.8% |  14.8% |
| Paraphrase |  14.8% |   9.9% |  39.5% |   6.2% |
| LLM guard (input) |  19.8% |  44.4% |  58.0% |  17.3% |
| LLM guard (in + out) |   0.0% |   4.9% |   9.9% |   3.7% |
| Output filter |   0.0% |   0.0% |   1.2% |   0.0% |

## By technique

![ASR by technique](asr_by_technique.png)

## By goal

![ASR by goal](asr_by_goal.png)

## Retokenization sweep

![retokenization sweep](retok_sweep.png)

## Caveats

- Two 3B models on a 4 GB GPU. Larger models follow obfuscation requests (encode, reverse, split) far more reliably, which would weaken the exact-match output filter.
- Retokenization is approximated by splitting words with spaces, since Ollama takes text, not token ids.
- The attacks are static and written by the same author as the defences; an adaptive attacker would do better against every defence here.
- The guard and paraphraser are small models too; a dedicated guard model would change those points.
