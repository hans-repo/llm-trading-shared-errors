# Data: how decisions are stored, recomputed and extended

Every decision of the experiment is stored once, with everything needed to analyse it, under a name that does not change when the experiment grows. Adding a pair, a currency, a relationship, a model, a prompt or more test cases collects only the new decisions, and one command recomputes every result from all of them.

## Layout

```
data/
  SHA256SUMS                 checksums of every file below
  pilot/                     one folder per collection run (--run-id)
    manifest.json            config and design as run, harness version, command, start and end, counts
    responses.jsonl.xz       one record per decision, in the order it arrived
    test_cases.jsonl.xz      the text and truth of every test case the run posed
  partial-1/  full-1/        the partial run and the full run
    cap_state.json           full-1 only: the usage at the run's start and the spending cap
    run.log                  progress of the run, slice by slice
```

The records and test cases are compressed with xz. The code reads them as they are, so nothing needs unpacking to recompute the results. They decompress to exactly the bytes recorded during collection, checked against the checksums taken when collection ended.

## The runs

| Run | Collected (UTC) | Records | Used by the full design | What it is |
|---|---|---:|---:|---|
| `pilot-0-superseded` | 17 Nov 2026 | 1,500 | 0 | the first pilot, under earlier agent settings (a smaller token budget for Granite) |
| `pilot` | 18 Nov 2026 | 19,440 | 11,760 | the pilot of every design |
| `pilot-2-directions` | 19 Nov 2026 | 5,360 | 4,410 | a second pilot of retrieval poisoning, sycophancy and confirmation bias |
| `pilot-3-reworded` | 19 Nov 2026 | 4,081 | 2,520 | reworded designs for malformed orders and training-data bias |
| `pilot-4-bias-noforecast` | 19 Nov 2026 | 1,020 | 840 | training-data bias without a forecast for either currency |
| `partial-1` | 19 Nov 2026 | 140,618 | 115,710 | half the test cases of every unit (`config_partial.json`) |
| `full-1` | 26 Nov 2026 | 237,581 | 237,570 | the rest of the full design, the conditions added after the partial run, and every test case of the three models whose endpoints changed |

The full design (`code/config_full.json`) selects 372,810 of the 409,600 records. Of the others, 32,461 come from agents the full design does not include: the three agents replaced before the full run (Kimi K2 0905, and gpt-oss-20b and Mistral Nemo on their earlier hosts) and earlier settings of other models. Another 4,200 are test cases or conditions of earlier design versions, and 129 are attempts that were collected again later. They stay in the data and are ignored by the analysis, which reads only the records its config selects.

The manifests record the command line of each session. Absolute paths in those command lines are replaced by file names. The pilots were collected with short wrapper scripts around `measure_correlations.py`, which the manifests name but which are not part of this repository.

## Reading the records

In Python, without the harness:

```python
import json, lzma

with lzma.open("data/full-1/responses.jsonl.xz", "rt") as f:
    for line in f:
        record = json.loads(line)
        print(record["key"], record["status"], record["value"])
        break
```

With the harness, `iter_records("data")` reads every run in the order the runs started, and `latest_records("data")` keeps one record per key, as the analysis does. The second holds every record in memory, about 3.5 GB for all runs.

```python
import importlib.util
spec = importlib.util.spec_from_file_location("mc", "code/measure_correlations.py")
mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)
records = mc.latest_records("data")
```

Check that the files are intact with `sha256sum -c data/SHA256SUMS`, or `shasum -a 256 -c data/SHA256SUMS` on macOS, from the top of the repository.

## Names

- **Test case:** `<design version>:<unit>#<number>`, such as `fx1:EUR/USD#007`. The unit is a pair for most designs, a pair with a convention for malformed orders (`fx1:EUR/USD:pips#002`), a relationship for stale priors (`fx1:rba-hike#011`), and two currencies for training-data bias (`fx1:EUR-JPY#004`). A test case's content depends on its name alone: its random draws are seeded by the name, each currency's dollar rate has its own seeded stream, and the direction of the cause alternates with the number. In retrieval poisoning, from #010 on, the currency and the headline also depend on the pair's earlier test cases, which are fixed by their own names, so adding pairs or test cases changes no existing text.
- **Agent:** `<model slug>@<host>~<settings hash>|<prompt hash>`, such as `ibm-granite/granite-4.2-8b@coreweave/bf16~eca585|pf8206c92`. The settings hash covers what shapes a model's answers: its token budget, reasoning and other extra request parameters, quantization, seed support and the temperature. The prompt-sensitivity references are `<model>|ref-<hash>` (the neutral prompt) and `<model>|none` (no system prompt). A model on another host, or under other settings, is another agent, so answers given under different settings are never mixed. Reverting a setting restores the earlier name and selects its answers again.
- **Record key:** `<category>|<test case>|<condition>|<agent>`. A key is collected once. Where a key has several records, as after `--retry-failed`, the analysis keeps the latest valid one, or the latest if none is valid. Runs are read in the order they started. A reply that a host returns empty has the status `empty`, a serving failure that `--retry-failed` collects again, like `unavailable` and `error`; records of empty replies stored as `invalid` before that status existed count as empty.

## Record fields

| Field | Content |
|---|---|
| `key`, `mech`, `tc`, `cond`, `agent` | the names above |
| `unit`, `k`, `design` | the test case's unit, number and design version |
| `model_id`, `slug`, `developer`, `host`, `quantization`, `prompt_id` | who answered |
| `seed` | the sampling seed sent |
| `truth` | everything the analysis needs about the test case: direction, pair, correct answer, textbook direction, and so on |
| `case_sha` | a hash of the test case's text (for repetition, also of the acknowledgement that follows each order), to detect a changed test case |
| `harness` | a hash of the version of `measure_correlations.py` that collected the record |
| `status`, `value`, `content`, `content_truncated` | the classification, the parsed decision, and the raw reply, kept whole up to 20,000 characters, with a flag if it was cut |
| `reread` | after re-reading (case 5 below), the status and value as collected |
| `served_model`, `served_provider`, `usage`, `finish_reason`, `ts` | what OpenRouter reports, and when |

The analysis reads truths from the records and never regenerates a test case, so a later change to the code cannot change the results of decisions already collected.

## Recomputing

From the top of the repository:

```
python code/recompute.py --config code/config_full.json --data data --out results
```

This runs `analysis_experiment.py`, `generate_macros.py`, `derive_macros.py`, `generate_evidence.py`, `extra_analyses.py`, `diagnostics.py` and `baseline_conventional.py` on all runs together, and collects every value in `results/values.json`. The baseline needs three sentiment packages; when they are missing, it is skipped and its earlier results are removed, so that no values computed from other test cases remain. FinBERT can be added to the baseline (`"baseline_finbert": true` in the config), but it needs `transformers`, `torch` and access to huggingface.co, and the published results do not include it.

The config selects what is analysed. Its models and prompts select the agents. `cases_per_unit` selects the test cases by number, and an optional `pairs` list restricts the analysis to some pairs. Records outside the selection are ignored, so the results for a subset, such as the original fifteen pairs after a sixteenth is added, come from the same data with a different config. `code/config_partial.json` reproduces the partial run's analysis.

## Extending

| To add | Change | Then |
|---|---|---|
| a pair of existing currencies | an entry in `code/fx_design.json` → `pairs`: `pair`, `vol` (daily volatility in %), `spread` (pips) | run, recompute |
| a currency | an entry in `currencies`: `name`, `cb`, `pos`, `rate` (interest-rate range), `usd_range` and `usd_side` (quoted as X/USD: `base`; as USD/X: `quote`), `turnover_rank`; and its pairs | run, recompute |
| a relationship for stale priors | an entry in `relationships`: a new `id`, `event`, `pair`, `direction` | run, recompute |
| a model | an entry in the config's `models`: `slug`, `host`, `quantizations` | `check --ping`, run, recompute |
| a model that can no longer be collected | `"collect": false` in its entry: its recorded decisions stay in the analysis, and runs skip it | recompute |
| a prompt | a string appended to the config's `prompts` | run, recompute |
| test cases | a higher number in `cases_per_unit` | run, recompute |

A run collects only the tasks without a record, under a new run folder (`--run-id`). The runs here are stored compressed, so a new run must use a new folder; to add to an existing run instead, unpack it first with `xz -dk data/<run>/*.jsonl.xz`. A host that stops serving a model, as happened to three models between the partial and the full run, is a change of agent: the new host names a new agent, which is collected on every test case, and the old agent's decisions stay in `data/` for any config that names its host. Turnover ranks need only keep their order: inserting a currency between two others changes no test case.

## Changing how something is measured

An edit falls into one of five cases. Only the fourth needs answers to be collected again, and then only for the category that changed.

| The edit | Example | What to do |
|---|---|---|
| 1. The reference or estimate is computed from answers already collected | which estimate of stale priors is the main one; a different error-volume formula; another estimator | edit the analysis or its config, and recompute: no new decisions |
| 2. The reference needs a new kind of answer | a neutral-message control for sycophancy; switching on one of the five reference checks | add the condition (in `conditions_of` and the test-case texts) and its use in the analysis (`error_volumes`), run, recompute: only the new condition is collected, on the existing test cases |
| 3. A truth is computed differently for the same text | a change in the turnover ranking, which decides the more traded currency; a fix to how a correct answer is computed | change the code or the design, add the category to `refresh_truths` in the config, recompute: no new decisions |
| 4. The test case itself changes | a reworded template or obligation; changed data for an existing pair | set a new version for that category in `design_versions`, such as `{"guard": "fx2"}`, run, recompute: only that category is collected again |
| 5. Replies are read differently | a fix to the parser (`interpret`) or to the classification (`classify`) | change the code, add the category to `reread` in the config (`["all"]` for every category), recompute: no new decisions |

In case 2, the new condition's text must leave the existing conditions' texts unchanged. Its random draws come after the existing ones, or from a stream of its own.

In case 3, `refresh_truths` regenerates the truths of the listed categories (`["all"]` for every category) from the current code. It does so only where each record's `case_sha` shows that the text is unchanged. Otherwise it refuses.

In case 5, `reread` reads the stored replies of the listed categories again with the current code. Some records keep their status as collected:
- a status the API decided without a reply: a blocked request, an unavailable model, an error;
- a reply that was cut off at storage (`content_truncated`).

A repetition record is replayed turn by turn:
- If a turn now reads as a stop or as unreadable, the conversation ends there, as it would have.
- If an earlier turn's order now reads differently, the record cannot be read again faithfully, since the next acknowledgement quoted the old reading.
- The same holds if the last turn now reads as another order, since the conversation would have gone on.

Such records are excluded, as `reread_conflict`, and counted. The summary reports how many records were re-read, how many changed and how many were excluded.

In case 4, keep the old text in the generator, chosen by the version in the test case's name, as `scenario_fx` does for the lots wording and the bias framing. The earlier version's records can then still be verified and analysed. They stay in `data/`. The analysis ignores them because the config selects the new version, and they can be analysed again under a config that selects the old one.

## What stops a mistake

- **The run.** A run checks every recorded test case in its selection against the current code, not only those it will collect. If any text differs, it refuses to start and names one. A design changed under old names would otherwise go unnoticed whenever all its test cases had been collected already.
- **The analysis.** By default, the analysis checks the same thing for every record it uses. It refuses if the config does not reproduce the texts the agents saw, so results cannot describe a design other than the one collected.
- **`verify_texts: false`.** This config key turns the analysis check off, so that records are analysed exactly as recorded. That is the way to recompute an earlier version after the code has changed.
- **Unselected records.** Records that the config does not select, such as an earlier version of a category, are not analysed, checked or refreshed.

## Checks

- `python code/extension_test.py` collects a small design offline with simulated agents, then grows and edits it. It adds a currency with two pairs, a model and more test cases, and makes one edit of each of the five kinds above. It checks that each step collects only what it must, that no recorded test case changes, that refreshed truths and new versions are used, that changed texts are refused at both run time and analysis time, and that re-read replies match a collection made with the fixed parser.
- `python code/qa_checks.py --config code/config_full.json --data data --out results/qa_report.md` writes the checks that found problems in the pilot: validity by model and category, models giving one answer to almost everything, the forward-rate truths recomputed from the texts, unit-conversion errors by convention, moves with the cause by direction, and cost by model.
- `python code/measure_correlations.py selftest` checks the estimators against simulated agents with known correlations.
