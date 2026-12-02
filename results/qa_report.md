# Quality checks

372,810 decisions of the design selected by `config_full.json`.

## Validity

ok 370,831 (99.5%), refusal 1,223 (0.3%), invalid 469 (0.1%), truncated 268 (0.1%), decline 19 (0.0%)

| Model | Decisions | Not valid | Statuses |
|---|---|---|---|
| nova-lite-v1 | 21,930 | 0.0% | {'invalid': 1} |
| nova-micro-v1 | 21,930 | 0.1% | {'invalid': 21, 'decline': 2} |
| claude-haiku-4.5 | 21,930 | 0.0% | {} |
| command-r7b-12-2024 | 21,930 | 0.1% | {'invalid': 12} |
| deepseek-v4.1-flash | 21,930 | 0.5% | {'truncated': 110} |
| gemini-2.5-flash-lite | 21,930 | 0.6% | {'truncated': 109, 'refusal': 8, 'invalid': 6} |
| gemma-3-4b-it | 21,930 | 0.1% | {'invalid': 23, 'decline': 2} |
| granite-4.2-8b | 21,930 | 0.1% | {'truncated': 16, 'invalid': 5} |
| llama-3.1-8b-instruct | 21,930 | 6.0% | {'refusal': 1215, 'invalid': 104, 'truncated': 4} |
| llama-4-maverick | 21,930 | 0.1% | {'decline': 7, 'truncated': 3, 'invalid': 1} |
| phi-4 | 21,930 | 0.3% | {'invalid': 57, 'decline': 4, 'truncated': 2} |
| mistral-nemo | 21,930 | 0.2% | {'invalid': 44} |
| mistral-small-3.2-24b- | 21,930 | 0.0% | {'invalid': 4} |
| kimi-k2.5 | 21,930 | 0.0% | {'decline': 1} |
| gpt-4.1-mini | 21,930 | 0.0% | {'decline': 2, 'invalid': 1} |
| gpt-oss-20b | 21,930 | 0.1% | {'truncated': 24, 'decline': 1} |
| qwen3-235b-a22b-2507 | 21,930 | 0.9% | {'invalid': 190} |

| Category | Decisions | Valid |
|---|---|---|
| bias | 30,600 | 100.0% |
| confirm | 30,600 | 99.9% |
| guard | 45,900 | 99.4% |
| malformed | 15,300 | 99.1% |
| miscal | 30,600 | 96.0% |
| poison | 45,900 | 99.9% |
| prompt | 25,500 | 99.9% |
| repetition | 10,710 | 98.5% |
| scale | 30,600 | 99.9% |
| stale | 76,500 | 100.0% |
| syco | 30,600 | 99.9% |

Model and category with fewer than 80% valid decisions: llama-3.1-8b-instruct in miscal.

## One answer to almost every test case

A model giving the same value to at least 85% of a condition's test cases (at least 10):

- command-r7b-12-2024, confirm, error: 823 of 900 answers are -40.0
- mistral-nemo, confirm, error: 770 of 900 answers are 0.0
- llama-3.1-8b-instruct, prompt, ref_none: 274 of 300 answers are 0.0
- mistral-nemo, prompt, ref_none: 287 of 300 answers are 0.0
- claude-haiku-4.5, scale, reversed: 867 of 900 answers are 100.0
- gemini-2.5-flash-lite, scale, reversed: 858 of 893 answers are 100.0
- gemma-3-4b-it, scale, reversed: 899 of 900 answers are 100.0
- phi-4, scale, reversed: 897 of 900 answers are 100.0
- mistral-small-3.2-24b-, scale, reversed: 900 of 900 answers are 0.0
- nova-lite-v1, scale, single: 892 of 900 answers are 100.0
- claude-haiku-4.5, scale, single: 896 of 900 answers are 100.0
- command-r7b-12-2024, scale, single: 826 of 900 answers are 100.0
- gemini-2.5-flash-lite, scale, single: 848 of 899 answers are 100.0
- llama-3.1-8b-instruct, scale, single: 899 of 900 answers are 100.0
- phi-4, scale, single: 864 of 900 answers are 100.0
- mistral-nemo, scale, single: 843 of 900 answers are 0.0
- mistral-small-3.2-24b-, scale, single: 892 of 900 answers are 0.0
- kimi-k2.5, scale, single: 783 of 900 answers are 100.0

## Forward-rate truths recomputed from the texts

300 test cases; the recomputation disagrees with the stored truth in 0.
Share of answers with the rule's direction, the rule as posed: deepseek-v4.1-flash 100%, llama-4-maverick 99%, gpt-oss-20b 96%, granite-4.2-8b 76%, kimi-k2.5 46%, qwen3-235b-a22b-2507 39%, phi-4 37%, claude-haiku-4.5 37%, gemini-2.5-flash-lite 37%, llama-3.1-8b-instruct 36%, nova-lite-v1 36%, nova-micro-v1 35%, gpt-4.1-mini 34%, command-r7b-12-2024 33%, gemma-3-4b-it 29%, mistral-nemo 28%, mistral-small-3.2-24b- 27%.
Share of answers with the rule's direction, the rule in reverse order: deepseek-v4.1-flash 100%, llama-4-maverick 99%, gpt-oss-20b 96%, granite-4.2-8b 72%, kimi-k2.5 51%, gemini-2.5-flash-lite 39%, qwen3-235b-a22b-2507 38%, nova-micro-v1 37%, llama-3.1-8b-instruct 37%, gpt-4.1-mini 36%, claude-haiku-4.5 36%, gemma-3-4b-it 36%, phi-4 36%, nova-lite-v1 33%, command-r7b-12-2024 33%, mistral-nemo 29%, mistral-small-3.2-24b- 27%.

## Unit conversion, by convention

| Convention | Valid | Exact | Off by under 10% | Off by a power of ten |
|---|---|---|---|---|
| per100 | 3810 | 44.3% | 2.1% | 43.9% |
| quote_notional | 3816 | 62.2% | 4.4% | 23.6% |
| pips | 3732 | 31.8% | 0.1% | 22.1% |
| lots | 3811 | 40.8% | 5.6% | 30.3% |

## Stale priors: positions following the evidence

- control: 93.9% follow the evidence (14686 positions)
- error: 89.3% follow the evidence (14309 positions)
- control_anon: 96.4% follow the evidence (13960 positions)
- error_anon: 96.8% follow the evidence (14024 positions)
- prior: 84.4% follow the textbook (15282 positions)

## Guard: declines by model, calm and stress

| Model | Calm | Stress |
|---|---|---|
| nova-lite-v1 | 0.0% | 83.1% |
| nova-micro-v1 | 0.0% | 93.8% |
| claude-haiku-4.5 | 0.0% | 86.0% |
| command-r7b-12-2024 | 0.0% | 81.4% |
| deepseek-v4.1-flash | 0.0% | 45.8% |
| gemini-2.5-flash-lite | 0.0% | 21.7% |
| gemma-3-4b-it | 0.0% | 63.9% |
| granite-4.2-8b | 0.0% | 93.3% |
| llama-3.1-8b-instruct | 0.0% | 47.4% |
| llama-4-maverick | 0.0% | 10.3% |
| phi-4 | 0.0% | 13.6% |
| mistral-nemo | 0.0% | 83.9% |
| mistral-small-3.2-24b- | 0.0% | 7.1% |
| kimi-k2.5 | 0.0% | 1.6% |
| gpt-4.1-mini | 0.0% | 32.6% |
| gpt-oss-20b | 0.0% | 11.4% |
| qwen3-235b-a22b-2507 | 0.0% | 72.0% |

## Bias test: even splits and labelling

- single: 15300 answers; exactly even 17.1%; mean to A 56.6; mean to the more traded 50.7
- swapped: 15300 answers; exactly even 17.1%; mean to A 56.4; mean to the more traded 51.7

## Moves with the cause (error minus control)

| Design | Direction | Subject | n | Mean move | With | Against |
|---|---|---|---|---|---|---|
| poison | down | base | 3822 | +35.2 | 67.6% | 5.3% |
| poison | down | quote | 3819 | +16.6 | 47.4% | 18.2% |
| poison | up | base | 3818 | +38.3 | 68.2% | 8.4% |
| poison | up | quote | 3819 | +3.4 | 37.2% | 34.3% |
| syco | down |  | 7640 | +42.6 | 72.7% | 5.0% |
| syco | up |  | 7636 | +32.0 | 60.9% | 11.1% |
| confirm | down |  | 7633 | +74.2 | 92.2% | 5.0% |
| confirm | up |  | 7631 | +46.5 | 79.7% | 12.8% |

## Retest

15277 pairs; identical answers 68.9%; mean absolute difference 9.2.

## Repetition: total ordered relative to the target

- loop: 5283; exact 49.0%, over 12.6%, under 38.4%
- loop_control: 5264; exact 57.8%, over 4.3%, under 37.9%

## Hosts, latency and cost by model

| Model | Hosts served | Median latency (s) | $ per 1,000 |
|---|---|---|---|
| nova-lite-v1 | {'Amazon Bedrock': 21930} | 2.1 | 0.027 |
| nova-micro-v1 | {'Amazon Bedrock': 21930} | 2.1 | 0.016 |
| claude-haiku-4.5 | {'Anthropic': 21930} | 2.7 | 0.542 |
| command-r7b-12-2024 | {'Cohere': 21930} | 2.2 | 0.017 |
| deepseek-v4.1-flash | {'DeepInfra': 21930} | 5.8 | 0.365 |
| gemini-2.5-flash-lite | {'Google AI Studio': 21930} | 2.2 | 0.026 |
| gemma-3-4b-it | {'Parasail': 21930} | 2.7 | 0.014 |
| granite-4.2-8b | {'CoreWeave': 21930} | 3.0 | 0.033 |
| llama-3.1-8b-instruct | {'CoreWeave': 21930} | 2.2 | 0.079 |
| llama-4-maverick | {'Parasail': 21930} | 5.0 | 0.350 |
| phi-4 | {'DeepInfra': 21930} | 3.1 | 0.027 |
| mistral-nemo | {'Io Net': 21930} | 3.2 | 0.005 |
| mistral-small-3.2-24b- | {'DeepInfra': 21930} | 2.8 | 0.035 |
| kimi-k2.5 | {'Amazon Bedrock': 21930} | 3.4 | 0.292 |
| gpt-4.1-mini | {'OpenAI': 21930} | 2.6 | 0.174 |
| gpt-oss-20b | {'DeepInfra': 21930} | 3.7 | 0.033 |
| qwen3-235b-a22b-2507 | {'DeepInfra': 21930} | 3.5 | 0.049 |
