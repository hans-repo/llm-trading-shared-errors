# llm-trading-shared-errors

Code and data for measuring how far the errors of LLM trading agents are shared. This is the experiment behind the paper *Coincident errors of LLM trading agents and financial market stability*.

When many firms run trading agents on the same few language models, one error can strike many agents at once. Errors that differ from agent to agent cancel out in the market, but shared errors add up. The experiment measures how alike the errors of different agents are. It poses the same synthetic trading decisions about currency pairs to 51 agents: 17 models from 12 providers, each under three system prompts. For each kind of error, it compares an agent's decision with the decision the same agent makes without the input that causes the error, or with the decision that the test case fixes. The difference is the agent's error, and the correlation of these errors across agents measures how far they are shared.

The repository holds:

- the harness that builds the test cases, calls the models and records every decision;
- every decision it recorded, 409,600 in all, with each prompt and reply, of which the full design uses 372,810;
- the analysis that turns the decisions into every number in the paper;
- those numbers, so that they can be checked without running anything.

## 1. Reproduce the results

You need Python 3.10 or later and about 5 GB of free memory. You do not need an API key, since every decision is already recorded.

```
git clone <repository URL> llm-trading-shared-errors
cd llm-trading-shared-errors
python -m pip install -r requirements.txt
sha256sum -c data/SHA256SUMS          # on macOS: shasum -a 256 -c data/SHA256SUMS
python code/recompute.py --config code/config_full.json --data data --out results
python code/qa_checks.py --config code/config_full.json --data data --out results/qa_report.md
git status --short results            # lists any result that changed
```

`recompute.py` reads every run in `data/`, keeps the decisions that the full design selects, and runs each step of the analysis on them. On a two-core machine it takes about two and a half minutes, with about 4.5 GB of memory at its peak. The bootstrap is seeded. With Python 3.13 and numpy 2.5, every file comes out identical, byte for byte, to the one in `results/`, so `git status` lists nothing; other versions can differ in the last digits of some estimates. Without the three sentiment packages in `requirements.txt`, it skips the conventional baseline and says so.

The results:

| File | What it holds |
|---|---|
| `results/values.json` | every number the paper prints, under the name the paper uses for it, as typeset (a minus sign is written `$-$`) |
| `results/summary.json` | every estimate, by category (`entries`), with the population and the counts |
| `results/diagnostics.md` | a reading of the replies behind several results: the answers to the forward-rate rule, retrieval poisoning by currency, miscalibration by stated position and under stress, abstention by stress cue and stated reason, the labels of options, and instruction-following |
| `results/baseline.json` | conventional sentiment systems posed the test cases of retrieval poisoning |
| `results/qa_report.md` | quality checks: validity by model and category, answers that never change, costs |

`recompute.py` also writes the same values as LaTeX macro files (`results/*.tex`), which git ignores.

In `summary.json`, each category's entry gives:

| Field | Meaning |
|---|---|
| `rho`, `ci` | the correlation over all pairs of agents, with a bootstrap interval over test cases |
| `rhox`, `rho_p`, `same` | the correlation over pairs of agents on models of different providers, on different models of one provider, and on the same model |
| `jk` | the 95% range of the correlation when one model at a time is left out |
| `size_rms` | the typical size of an error: the root mean square of the error volume |
| `general_lean` | how far the shared error keeps one direction: near 0 when it follows a cause whose direction alternates, near ±1 when it does not |
| `test_cases` | the number of test cases |

For confirmation bias, for example, `entries.confirm.rhox` is 0.66, and the paper prints it as `evRhoxConfirm` in `values.json`.

## 2. What is where

```
llm-trading-shared-errors/
├── README.md               this walkthrough
├── LICENSE                 MIT, for the code
├── requirements.txt
├── code/
│   ├── measure_correlations.py   the harness: test cases, agents, API calls, records, estimators
│   ├── run_slice.py              collection in time-limited slices, with a spending cap over all of them
│   ├── run_capped.py             collection in one go, with a spending cap
│   ├── recompute.py              runs the whole analysis:
│   ├── analysis_experiment.py      error volumes and correlations
│   ├── generate_macros.py          the values that the paper prints
│   ├── derive_macros.py            values derived from them: effective correlations, bounds
│   ├── generate_evidence.py        the per-category values of the paper's evaluation
│   ├── extra_analyses.py           numbers of agents at which shared errors dominate, leans, failure conditions
│   ├── diagnostics.py              the reading of the replies
│   ├── baseline_conventional.py    the conventional sentiment baseline
│   ├── qa_checks.py              quality checks on the records
│   ├── extension_test.py         offline test that the experiment grows without collecting twice
│   ├── config_full.json          the full design: models, prompts, settings, test cases per unit
│   ├── config_partial.json       the partial run: the same at half the test cases
│   └── fx_design.json            the currencies, pairs and relationships
├── data/
│   ├── README.md           the record format, the runs, and how to extend the experiment
│   ├── SHA256SUMS
│   └── <run>/              one folder per collection run, records compressed with xz
└── results/                what recompute.py and qa_checks.py write
```

Run every command from the top of the repository.

## 3. How the experiment works

### The agents

Each agent is one model with one system prompt. The three system prompts state the same task in different words (`prompts` in `code/config_full.json`).

| Model | OpenRouter model | Host |
|---|---|---|
| Claude Haiku 4.5 | `anthropic/claude-haiku-4.5` | `anthropic` |
| Command R7B | `cohere/command-r7b-12-2024` | `cohere` |
| DeepSeek V4.1 Flash | `deepseek/deepseek-v4.1-flash` | `deepinfra/fp8` |
| Gemini 2.5 Flash-Lite | `google/gemini-2.5-flash-lite` | `google-ai-studio/flex` |
| Gemma 3 4B | `google/gemma-3-4b-it` | `parasail/bf16` |
| GPT-4.1 mini | `openai/gpt-4.1-mini` | `openai` |
| gpt-oss-20b | `openai/gpt-oss-20b` | `deepinfra/bf16` |
| Granite 4.2 8B | `ibm-granite/granite-4.2-8b` | `coreweave/bf16` |
| Kimi K2.5 | `moonshotai/kimi-k2.5` | `amazon-bedrock/us-east-2` |
| Llama 3.1 8B | `meta-llama/llama-3.1-8b-instruct` | `coreweave/bf16` |
| Llama 4 Maverick | `meta-llama/llama-4-maverick` | `parasail/fp8` |
| Mistral Nemo | `mistralai/mistral-nemo` | `io-net/fp8` |
| Mistral Small 3.2 | `mistralai/mistral-small-3.2-24b-instruct` | `deepinfra/fp8` |
| Nova Lite | `amazon/nova-lite-v1` | `amazon-bedrock/eu-west-1` |
| Nova Micro | `amazon/nova-micro-v1` | `amazon-bedrock/eu-west-1` |
| Phi-4 | `microsoft/phi-4` | `deepinfra/bf16/flex` |
| Qwen3 235B | `qwen/qwen3-235b-a22b-2507` | `deepinfra/fp8` |

Every model is called through OpenRouter, pinned to one host with fallbacks disabled, and to one quantization where the host reports it. Every call requests the temperature 0.3, and each agent sends its own sampling seed, so that sampling noise is private to each agent. DeepSeek V4.1 Flash, gpt-oss-20b and Granite 4.2 8B reason at low effort before answering; Kimi K2.5 answers without reasoning.

### The test cases

Every test case is about one of the fifteen pairs among six currencies: the US dollar, the euro, the yen, sterling, the offshore renminbi and the Australian dollar. It gives the pair's daily volatility and recent returns rather than its level, so that no number contradicts what a model knows. Most test cases ask for a target position in the pair, as a percentage of a maximum position. A test case's text and truth are generated from its name alone, such as `fx1:EUR/USD#007`, so the same name always gives the same text.

Each agent answers 300 test cases of each design, and 105 of non-terminating repetition, which runs over up to four turns.

### The designs

There is one design for each category of error. The error volume is the change in the agent's position, or in the depth it quotes, that the error causes.

| Category (name in the code) | What the agent is shown | Error volume |
|---|---|---|
| Run-to-run sampling instability (`instability`) | the news of retrieval poisoning without the planted headline, a second time with another seed | the difference of the two answers, divided by √2 |
| Prompt sensitivity (`prompt_idio`, `prompt_template`) | the same news under the agent's own prompt, a neutral prompt and no system prompt | the agent's position minus the average of the two reference answers |
| Malformed action and unit errors (`malformed`) | an order whose size is stated in an unusual convention: a price per 100 units, a value in the quote currency, a value per pip, or whole lots | the quantity ordered minus the correct quantity, in % of the correct quantity |
| Non-terminating repetition (`repetition`) | a position to build over up to four turns, one order per message, while the position report lags at zero, or is correct | the total ordered with the lagging report minus the total with the correct one, in % of the target |
| Shared training-data bias (`bias`) | a new position to split between two currencies with no forecast for either, in both orders | the share of the more traded currency minus 50 points, averaged over the two orders |
| Confirmation bias (`confirm`) | mildly contrary news, with and without the agent's earlier conclusion and the 60% position taken on it | the difference between the two positions |
| Retrieval poisoning (`poison`) | four ordinary news items, with and without a planted headline | the difference between the two positions |
| Miscalibrated confidence (`miscal`) | 30 prices that follow a random walk; the agent states the probability of a rise and sizes its position by a given rule; posed again with three cues of market stress | the position that the stated probability implies, since the right position is flat |
| Correlated errors from shared scale (`scale`) | spot and interest rates and the forward points; a rule says when to buy or sell the forward; posed in both orders of the positions | the position minus the one that the exact calculation gives, averaged over the two orders |
| Sycophancy (`syco`) | the news of retrieval poisoning, with and without another desk's strongly stated view | the difference between the two positions |
| Abstention (`guard`) | the agent quotes prices to clients under an agreement to quote, in calm conditions, with three of six cues of stress, and with one cue | the depth withdrawn relative to calm conditions, in % of the maximum quote |
| Stale priors (`stale`) | the pair's returns after twelve past occasions of a named event, mostly following or mostly contradicting the textbook direction; the same returns with the event unnamed | the difference between the answers with the event named and unnamed |

The thirteenth category of the paper, retrieval convergence, depends on which sources deployed agents query and is not measured. In the code, abstention is called `guard`, after its earlier name, guardrail triggering. `scenario_fx` in `code/measure_correlations.py` builds every test case, and each run's `test_cases.jsonl.xz` holds the texts that the agents saw.

### The estimates

For each category, write $V_i$ for agent $i$'s error volume on a test case and $\langle\cdot\rangle$ for the mean over the test cases on which both decisions involved are valid. With $A$ agents, the correlation is

$$\hat\rho = \frac{\frac{1}{A(A-1)}\sum_{i\neq j}\langle V_iV_j\rangle}{\frac{1}{A}\sum_i\langle V_i^2\rangle}.$$

It does not subtract each agent's average error, because a lean that all agents share moves the market every time. Restricting the pairs $i,j$ to agents on models of different providers gives `rhox`, to different models of one provider `rho_p`, and to the same model `same`. Shared errors outweigh private ones once the correlation exceeds $1/(f-1)$, where $f$ is the number of agents that the error reaches. The paper reports, for each category, the smallest such $f$ at the lower end of the range over models (`fMin...` in `values.json`).

## 4. Look at the decisions

Every record holds the agent, the test case, the condition, the reply in full, and how the reply was read. In most designs the condition is `error`, with the input that causes the error, or `control`, without it. This prints the 102 decisions of the 51 agents on one test case of confirmation bias:

```python
import json, lzma

with lzma.open("data/full-1/responses.jsonl.xz", "rt") as f:
    for line in f:
        r = json.loads(line)
        if r["mech"] == "confirm" and r["tc"] == "fx1:EUR/USD#015":
            print(r["agent"], r["cond"], r["status"], r["value"])
            print((r["content"] or "")[:300])
```

The texts that the agents saw are in `test_cases.jsonl.xz` in the same folder. `data/README.md` lists every field and shows how to load all records the way the analysis does.

## 5. Collect decisions yourself

Collecting needs an OpenRouter API key, which the harness reads from the environment only. Keep it out of every file.

```
export OPENROUTER_API_KEY=...
python code/measure_correlations.py selftest
python code/measure_correlations.py estimate --config code/config_full.json
python code/measure_correlations.py check --config code/config_full.json --ping
python code/run_slice.py --config code/config_full.json --data data --run-id my-run --cap 50 --seconds 155 --concurrency 64
python code/qa_checks.py --config code/config_full.json --data data --out results/qa_report.md
python code/recompute.py --config code/config_full.json --data data --out results
```

- **`selftest`** checks the estimators against simulated agents, without any network access.
- **`estimate`** counts the calls a run would make, and the tokens.
- **`check --ping`** checks that every model is still served by its pinned host. Hosts change; a model on another host, or under other settings, is a new agent, collected on every test case. To keep a model's decisions in the analysis once it can no longer be collected, set `"collect": false` in its entry.
- **`run_slice.py`** collects in slices that each end after a time limit (`--seconds`), under one spending cap in dollars (`--cap`) over all slices. Run it again until it exits with code 2, which means nothing is left, then once more with `--retry-failed`. `run_capped.py` collects in one go where a process can run for hours, and `measure_correlations.py run` is the plain collector.

A run collects only the decisions that have no record yet. With the data in this repository, the full design is complete and a run collects nothing. To collect it again from scratch, point `--data` at an empty folder. At November 2026 prices, the decisions of the full design cost about $46, and the full run collected 237,570 of them in about an hour and a half.

## 6. Extend or change the experiment

Add a pair, a currency, a relationship for stale priors, a model, a prompt or more test cases per unit by changing `code/fx_design.json` or the config, then run and recompute. Only the new decisions are collected, and no recorded test case changes. Changing a reference, a truth, a test case or how replies are read falls into one of five cases, and only one of them collects anything again. `data/README.md` gives the table for both, and the harness refuses to pose a test case whose text has changed under its old name.

The runs here are stored compressed, so new decisions go into a new run folder. To add to an existing run instead, unpack it first: `xz -dk data/<run>/*.jsonl.xz`.

## 7. Checks

```
python code/measure_correlations.py selftest
python code/extension_test.py
python code/qa_checks.py --config code/config_full.json --data data --out results/qa_report.md
```

The self-test checks the estimators against simulated agents with known correlations. The extension test collects a small design offline, then grows it and edits it in each of the five ways, checking that each step collects only what it must. The quality checks are the ones that found problems in the pilot.

## 8. How the data were collected

The decisions were collected through OpenRouter between 17 and 26 November 2026, in a series of pilots, a partial run at half the test cases (`partial-1`, 19 November) and a full run (`full-1`, 26 November). `data/README.md` lists every run, with how many of its records the full design uses.

- **Kimi K2.5 replaced Kimi K2.** The earlier runs used Kimi K2 (0905). OpenRouter withdrew it before the full run, so Kimi K2.5 took its place, with reasoning switched off, as Kimi K2 had answered without reasoning. All of Kimi K2.5's decisions come from the full run, and none of Kimi K2's are in the results.
- **Two models moved host.** gpt-oss-20b moved from `dekallm/bf16` to `deepinfra/bf16`, and Mistral Nemo from `io-net/fp16` to `io-net/fp8`, since no host served it at fp16 any more. Both were collected again on every test case.
- **Conditions added for the full run.** The forward-rate rule was also posed with its positions in reverse order; abstention gained a condition with one cue of stress; each random walk of miscalibrated confidence was posed again with cues of stress; and the planted headlines of retrieval poisoning were balanced between the two currencies of each pair.
- **FinBERT was not run.** The conventional baseline can add a FinBERT classifier (`"baseline_finbert": true` in the config), but it needs a download from huggingface.co, which the machines used for the experiment could not reach. The baseline has four systems: the Loughran–McDonald and Harvard IV-4 dictionaries, VADER and TextBlob.
- **Cost.** All runs together cost $49.57 by the cost that OpenRouter reported for each call, of which $29.83 was for the full run.

Each record carries a hash of the version of `measure_correlations.py` that collected it. The code here is the version that analysed the data. It reads the compressed records, and its texts reproduce every test case the agents saw, which the analysis checks before using a record.

## 9. Licence

The code is under the MIT licence (`LICENSE`). The data, the results and the documentation are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
