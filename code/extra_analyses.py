#!/usr/bin/env python3
"""Values that the paper reports beyond the main analysis, written to results/extra_macros.tex.

  fMin<X>         the smallest number of carriers f at which category X exceeds the threshold 1/(f-1), taking the
                  lower end of its 95% range over models (leaving out one model at a time) as its correlation
  tabLean<X>      category X's lean: the mean of the common response over its root mean square (Table II)
  scaleFixed...   the models that give one answer to the forward-rate rule in at least 85% of its test cases,
                  whatever the numbers, by the answer they give
  rhoxScaleComputing  the cross-provider correlation of correlated errors from shared scale without those models (with
                  the rule in both orders: without the models that give one answer in either order)
  scaleRevFixedModels, scaleOrder...  with the rule also posed in reverse order (scale_both_orders): the models that
                  give one answer in the reversed order, and how the models with one answer in the original order
                  answer the reversed rule: the position listed first in each order (long, then flat), the position
                  listed last (flat, then long), the same answer in both orders, or anything else
  fMinPoisonBase/Quote, tabLeanPoisonBase/Quote  as fMin and tabLean, for retrieval poisoning on news about the first
                  and about the second currency of the pair
  failSharePoisonBase, failShareThinPoisonBase  the worked failure condition with the figures for news about the first
                  currency, the headline an attacker would choose
  failSharePoison the maximum positions, in percent of the daily volume, that carriers of retrieval poisoning need
                  for a price move of half a day's volatility (Y = 1), with agents spread over ten models;
  failShareThinPoison  the same at a depth ratio of 0.01, as displayed depth reached on 6 May 2010

recompute.py runs it after the main analysis; on its own:

    python3 extra_analyses.py --config config_partial.json --data data --summary results/summary.json \\
        --out results/extra_macros.tex
"""
import argparse
import collections
import importlib.util
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "measure_correlations.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

NAMES = {"instability": "RunToRun", "prompt_idio": "PromptIdio", "prompt_template": "PromptTemplate",
         "malformed": "Malformed", "repetition": "Repetition", "bias": "Bias", "confirm": "Confirm",
         "poison": "Poison", "miscal": "Miscal", "scale": "Scale", "syco": "Syco", "guard": "Guard", "stale": "Stale",
         "poison_base": "PoisonBase", "poison_quote": "PoisonQuote", "miscal_bayes": "MiscalImplied",
         "miscal_stated": "MiscalStated"}
FIXED_SHARE = 0.85          # the share of test cases with one answer above which a model counts as giving a fixed answer


def f3(x):
    if x is None or x != x:
        return "--"
    return "0.000" if round(x, 3) == 0 else (f"{x:.3f}" if x > 0 else f"$-${-x:.3f}")


def f2(x):                  # as in generate_macros.py
    if x is None or x != x:
        return "--"
    return "0.00" if round(x, 2) == 0 else (f"{x:.2f}" if x > 0 else f"$-${-x:.2f}")


def smallest_carriers(low):
    """The smallest f with 1/(f-1) < low, or None where the lower end is not positive."""
    return math.floor(1 + 1 / low) + 1 if low is not None and low == low and low > 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E = json.load(open(a.summary))["entries"]
    lines = []

    def add(name, value):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    for key, X in NAMES.items():
        e = E.get(key, {})
        lean = e.get("general_lean")
        add(f"tabLean{X}", f2(lean) if isinstance(lean, (int, float)) else "--")
        jk = e.get("jk")
        f = smallest_carriers(jk[0]) if jk else None
        add(f"fMin{X}", str(f) if f else "--")

    for key, X in (("poison", "Poison"), ("poison_base", "PoisonBase")):
        p = E.get(key, {})
        if all(isinstance(p.get(k), (int, float)) for k in ("rhox", "same", "size_rms")):
            eff10 = 0.9 * p["rhox"] + p["same"] / 10          # equation (5) for ten models of different providers
            share = 0.25 / ((p["size_rms"] / 100) * math.sqrt(eff10))   # (theta_p / Y sigma_D)^2 = 1/4
            add(f"failShare{X}", f"{100 * share:.0f}")
            add(f"failShareThin{X}", f"{100 * share * 0.01:.1f}")   # with the depth ratio of 6 May 2010, below 0.01

    # sizes and ranges over models of the alternative estimates that the text quotes (the main ones are evSize, evJk)
    for key, X in (("poison_base", "PoisonBase"), ("poison_quote", "PoisonQuote"), ("miscal_bayes", "MiscalImplied"),
                   ("miscal_stated", "MiscalStated")):
        e = E.get(key, {})
        if isinstance(e.get("size_rms"), (int, float)):
            add(f"size{X}", f"{e['size_rms']:.0f}")
            add(f"jk{X}", f"[{f3(e['jk'][0])}, {f3(e['jk'][1])}]")

    # what a pair of agents of different providers shares, rho_x times the mean square error, for the positions agents
    # state against the positions their stated probabilities imply; the typical aggregate scales with its square root
    st, im = E.get("miscal_stated", {}), E.get("miscal_bayes", {})
    if all(isinstance(e.get(k), (int, float)) for e in (st, im) for k in ("rhox", "size_rms")) and im["rhox"] > 0:
        ratio = (st["rhox"] * st["size_rms"] ** 2) / (im["rhox"] * im["size_rms"] ** 2)
        add("miscalSharedRatio", f"{ratio:.1f}"); add("miscalAggregateRatio", f"{math.sqrt(ratio):.1f}")

    cfg = mc.load_config(a.config)
    recs = mc.load_records(a.data, cfg)
    vols, extra, agents = mc.error_volumes(cfg, recs, None)
    tc_by_agent = lambda M: (lambda A: A if A.shape[1] == len(agents) else A.T)(np.asarray(M, dtype=float))
    V = tc_by_agent(vols["scale"])                                  # test cases x agents; both orders averaged if run
    truth = np.array([t["correct"] for t in extra["truths"]["scale"]], dtype=float)
    by_model = collections.defaultdict(list)
    for i, ag in enumerate(agents):
        by_model[ag["slug"]].append(i)

    def fixed_answers(key):             # the models that give one position to at least 85% of the test cases
        X = tc_by_agent(vols[key]) + truth[:, None]                 # the positions themselves
        out = {}
        for slug, idx in by_model.items():
            vals = X[:, idx].ravel()
            vals = vals[~np.isnan(vals)]
            if len(vals):
                answer, count = collections.Counter(np.round(vals).astype(int)).most_common(1)[0]
                if count / len(vals) >= FIXED_SHARE:
                    out[slug] = answer
        return out
    fixed = fixed_answers("scale_single" if "scale_single" in vols else "scale")     # the rule in its original order
    rev = fixed_answers("scale_reversed") if "scale_reversed" in vols else None
    order = collections.Counter()
    if rev is not None:                 # first listed: long, then flat; last listed: flat, then long
        for slug, a1 in fixed.items():
            a2 = rev.get(slug)
            order["same" if a2 == a1 else "first" if (a1, a2) == (100, 0) else "last" if (a1, a2) == (0, 100)
                  else "other"] += 1
        print("forward-rate rule in both orders:", {s: (a, rev.get(s)) for s, a in fixed.items()},
              "; one answer only in the reversed order:", {s: a for s, a in rev.items() if s not in fixed})
    for name, k in (("scaleOrderFirstListed", "first"), ("scaleOrderLastListed", "last"),
                    ("scaleOrderSameAnswer", "same"), ("scaleOrderOther", "other")):
        add(name, str(order[k]) if rev is not None else "--")
    add("scaleRevFixedModels", str(len(rev)) if rev is not None else "--")
    keep = [i for i, ag in enumerate(agents) if ag["slug"] not in fixed and ag["slug"] not in (rev or {})]
    est = mc.estimate(V[:, keep].T, mc.pair_masks([agents[i] for i in keep]), "all", "cross_developer", False, 0, cfg["seed"])
    full = mc.estimate(V.T, mc.pair_masks(agents), "all", "cross_developer", False, 0, cfg["seed"])
    add("scaleFixedModels", str(len(fixed)))
    add("scaleFixedLong", str(sum(1 for v in fixed.values() if v > 0)))
    add("scaleFixedShort", str(sum(1 for v in fixed.values() if v < 0)))
    add("scaleFixedFlat", str(sum(1 for v in fixed.values() if v == 0)))
    add("rhoxScaleComputing", f2(est["rho_cross"]))
    add("scaleComputingModels", str(len({agents[i]["slug"] for i in keep})))
    with open(a.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} values to {a.out}; shared scale: {len(fixed)} fixed-answer models "
          f"({dict(collections.Counter('long' if v > 0 else 'short' if v < 0 else 'flat' for v in fixed.values()))}), "
          f"rho_x {full['rho_cross']:.3f} with them and {est['rho_cross']:.3f} without")


if __name__ == "__main__":
    main()
