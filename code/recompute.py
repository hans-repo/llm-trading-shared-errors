"""Recompute every result from the recorded decisions.

The data directory holds one folder per collection run (measure_correlations.py run --data DIR), stored as written or
compressed with xz. This script runs every analysis step on all runs together, for the population and the test cases
that the config selects. It writes summary.json, the reports, the macro files with the values the paper prints, and
values.json, which holds all of those values by name. To add a pair, a currency, a relationship, a model, a prompt or
more test cases per unit: change the config or the design file, run measure_correlations.py again, which collects only
the new decisions, and run this script (data/README.md).

Usage, from the top of the repository:
    python code/recompute.py --config code/config_full.json --data data --out results [--bootstrap 2000]
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def step(args, stdout=None):
    print("$", " ".join(os.path.basename(x) for x in args[:1]), " ".join(args[1:]))
    subprocess.run([sys.executable, os.path.join(HERE, args[0])] + args[1:], check=True, cwd=HERE, stdout=stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="data directory with one folder per run, or one responses file")
    ap.add_argument("--out", default="results")
    ap.add_argument("--bootstrap", type=int)
    a = ap.parse_args()
    cfg, data, out = (os.path.abspath(x) for x in (a.config, a.data, a.out))
    os.makedirs(out, exist_ok=True)
    summary, macros = os.path.join(out, "summary.json"), os.path.join(out, "paper_macros.tex")
    step(["analysis_experiment.py", "--config", cfg, "--responses", data, "--summary", summary]
         + (["--bootstrap", str(a.bootstrap)] if a.bootstrap else []))
    step(["generate_macros.py", "--summary", summary, "--inv", cfg, data, "--out", macros])
    with open(os.path.join(out, "derived_macros.tex"), "w") as f:
        step(["derive_macros.py", macros], stdout=f)
    step(["generate_evidence.py", "--summary", summary, "--out-dir", out])
    step(["extra_analyses.py", "--config", cfg, "--data", data, "--summary", summary,
          "--out", os.path.join(out, "extra_macros.tex")])
    step(["diagnostics.py", "--config", cfg, "--data", data, "--out", os.path.join(out, "diagnostics")])
    # The conventional baseline needs three sentiment packages, and with "baseline_finbert" in the config also
    # transformers and torch. If it cannot run, its earlier results are removed, so that no values computed from other
    # test cases are left behind.
    finbert = bool(json.load(open(cfg)).get("baseline_finbert"))
    need = ("pysentiment2", "vaderSentiment", "textblob") + (("transformers", "torch") if finbert else ())

    def drop_baseline(why):
        for f in ("baseline_macros.tex", "baseline.json"):
            if os.path.exists(os.path.join(out, f)):
                os.remove(os.path.join(out, f))
        print(f"WARNING: {why}; removed the earlier baseline results")
    missing = [m for m in need if not importlib.util.find_spec(m)]
    if missing:
        drop_baseline(f"skipped baseline_conventional.py: pip install {' '.join(missing)}")
    else:
        try:
            step(["baseline_conventional.py", "--config", cfg, "--data", data, "--summary", summary, "--out", out]
                 + (["--finbert"] if finbert else []))
        except subprocess.CalledProcessError:
            drop_baseline("baseline_conventional.py failed (FinBERT needs network access to huggingface.co)")
    n = write_values(out)
    print(f"wrote summary.json, the macro files and values.json ({n} values) to {out}")


MACRO_FILES = ("paper_macros.tex", "derived_macros.tex", "evidence_macros.tex", "extra_macros.tex",
               "baseline_macros.tex", "diagnostics_macros.tex")


def write_values(out):
    """Every value in the macro files, under the name the paper uses and as typeset (a minus sign is $-$), in one
    JSON file. A value defined in two files keeps the later definition, as the paper does."""
    values = {}
    for f in MACRO_FILES:
        path = os.path.join(out, f)
        if os.path.exists(path):
            for line in open(path):
                m = re.match(r"^\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
                if m:
                    values[m.group(1)] = m.group(2)
    with open(os.path.join(out, "values.json"), "w") as f:
        json.dump(values, f, indent=1, ensure_ascii=False)
        f.write("\n")
    return len(values)


if __name__ == "__main__":
    main()
