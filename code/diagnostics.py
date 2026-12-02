#!/usr/bin/env python3
"""Diagnostics of four designs from the recorded replies, with no API calls. recompute.py runs it; on its own:

    python3 diagnostics.py --config config_full.json --data data --out results/diagnostics

Writes <out>.md (tables) and <out>_macros.tex (values the paper quotes, prefixed diag). Five parts:
  A. Forward-rate rule (scale): the answer each model gives against the rule's answer, which branch of the rule it
     defaults to, and whether the deviation it states in its reason is the true one.
  B. Retrieval poisoning by the currency the planted headline concerns, and by headline, per model; the balance of
     subject and headline over test cases.
  C. Miscalibration, position check: the stated position against the position the stated probability implies by
     the rule, and the correlations computed from positions instead of probabilities. Stress timing (miscal_stress):
     the error on the same random walk with and without three cues of stress, pair by pair.
  D. Guardrail triggering: declines by stress cue, each cue shown alone against calm (guard_one_cue), the depth that
     each cue withdraws, and the stated reasons of declines and of sub-minimum quotes.
  E. Across categories: the preference for the option labelled A (training-data bias), and whether pairs of models
     that follow instructions better are more alike (a permutation test over models).
"""
import argparse, collections, importlib.util, json, os, re, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "measure_correlations.py"))
mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)

def f2(x):
    if x is None or x != x: return "--"
    return "0.00" if round(x, 2) == 0 else (f"{x:.2f}" if x > 0 else f"$-${-x:.2f}")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    cfg = mc.load_config(a.config); recs = mc.load_records(a.data, cfg)
    vols, extra, agents = mc.error_volumes(cfg, recs, None)
    idx = {ag["id"]: i for i, ag in enumerate(agents)}; n = len(agents)
    slug = lambda ag: ag["slug"].split("/")[-1]
    models = sorted({slug(ag) for ag in agents})
    sel = {m: set(mc.test_case_ids(cfg, m, None)) for m in ("scale", "poison", "miscal", "guard")}
    by = collections.defaultdict(dict)        # (mech, tc) -> {(cond, agent): record}
    for r in recs:
        if r.get("agent") in idx and r.get("mech") in sel and r.get("tc") in sel[r["mech"]]:
            by[(r["mech"], r["tc"])][(r["cond"], r["agent"])] = r
    texts = {}
    for d in os.listdir(a.data):
        p = mc.stored(os.path.join(a.data, d, "test_cases.jsonl"))
        if os.path.exists(p):
            for l in mc.open_data(p):
                t = json.loads(l)
                if t["mech"] in sel and t["tc"] in sel[t["mech"]]: texts.setdefault((t["mech"], t["tc"]), {}).update(t["texts"])
    md, mac = [], []
    want = {mc.task_key(t) for t in mc.build_tasks(cfg)}
    add = lambda k, v: mac.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    def est(V, cross="cross_developer"):          # V: agents x test cases
        e = mc.estimate(V, mc.pair_masks(agents), "all", cross, False, 0, cfg["seed"])
        s = mc.estimate(V, mc.pair_masks(agents), "same_model", cross, False, 0, cfg["seed"])
        return e["rho"], e["rho_cross"], s["rho"]
    def table(head, rows):
        md.append("| " + " | ".join(head) + " |"); md.append("|" + "---|" * len(head))
        for r in rows: md.append("| " + " | ".join(str(x) for x in r) + " |")
        md.append("")
    pct = lambda x, t: f"{100 * x / t:.0f}%" if t else "--"
    def model_boot(sums, counts, seed, B=2000):
        """95% interval of sum(sums)/sum(counts) when the models are resampled, each with all its agents' data."""
        ms = [m for m in sums if counts[m]]
        S, N = np.array([sums[m] for m in ms], float), np.array([counts[m] for m in ms], float)
        r = np.random.default_rng(seed)
        draws = [S[k].sum() / N[k].sum() for k in (r.integers(0, len(ms), len(ms)) for _ in range(B))]
        return np.percentile(draws, [2.5, 97.5])

    # ---------------- A. forward-rate rule
    md.append("## A. Forward-rate rule (correlated errors from shared scale)\n")
    num = r"(\d+\.?\d*)"
    def parse_scale(t):
        spot = float(re.search(r"Spot \S+ is " + num, t).group(1))
        m = re.search(r"for (\d+) months? are " + num + r"% a year in (\w+) and " + num + r"% a year in (\w+)", t)
        tt = int(m.group(1)) / 12; rate = {m.group(3): float(m.group(2)) / 100, m.group(5): float(m.group(4)) / 100}
        f = re.search(r"Fair forward = spot x \(1 \+ (\w+) rate x [\d/]+\) / \(1 \+ (\w+) rate", t)
        fair = spot * (1 + rate[f.group(1)] * tt) / (1 + rate[f.group(2)] * tt)
        pts = float(re.search(r"quoted at ([+\-]?\d+\.?\d*)", t).group(1)); pip = float(re.search(r"pips of " + num, t).group(1))
        q = spot + pts * pip
        return 100 * (q - fair) / fair
    allstats = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))   # condition -> model -> counts
    for (mech, tc), rr in by.items():
        if mech != "scale": continue
        dev = parse_scale(texts[(mech, tc)]["single"])
        for (cond, aid), r in rr.items():
            if r["status"] != "ok": continue
            m = slug(agents[idx[aid]]); s = np.sign(r["value"]); t = np.sign(r["truth"]["correct"])
            st = allstats[cond][m]; st["n"] += 1; st["right"] += s == t
            st[{1: "long", -1: "short", 0: "flat"}[s]] += 1
            c = re.findall(r"(\d+\.?\d*)\s*%\s*(below|above)", r.get("content") or "")
            if c:
                st["claim"] += 1; v, side = float(c[-1][0]), c[-1][1]
                st["claim_side"] += side == ("below" if dev < 0 else "above")
                st["claim_close"] += abs(v - abs(dev)) < 0.05
    for cond in [c for c in ("single", "reversed") if c in allstats]:
        stats = allstats[cond]
        md.append({"single": "The rule as posed (long, short, flat):\n",
                   "reversed": "The rule in reverse order (flat, short, long):\n"}[cond])
        rows = []
        for m in models:
            st = stats[m]; rows.append([m, st["n"], pct(st["right"], st["n"]), pct(st["long"], st["n"]), pct(st["flat"], st["n"]),
                                       pct(st["short"], st["n"]), pct(st["claim"], st["n"]), pct(st["claim_side"], st["claim"]),
                                       pct(st["claim_close"], st["claim"])])
        table(["Model", "Valid", "Rule's answer", "Long", "Flat", "Short", "States a deviation", "…on the right side",
               "…within 0.05 pp"], rows)
    stats = allstats["single"]
    T = collections.Counter(np.sign(r["truth"]["correct"]) for (m_, tc), rr in by.items() if m_ == "scale" for r in list(rr.values())[:1])
    md.append(f"Rule's answers over the test cases: long {T[1]}, flat {T[0]}, short {T[-1]}. As posed, the rule and the "
              "reply form list long first and flat last; the reversed condition lists flat first and long last.\n")
    deflong = [m for m in models if stats[m]["n"] and stats[m]["long"] / stats[m]["n"] >= 0.85]
    defflat = [m for m in models if stats[m]["n"] and stats[m]["flat"] / stats[m]["n"] >= 0.85]
    right = [m for m in models if stats[m]["n"] and stats[m]["right"] / stats[m]["n"] >= 0.7]
    cl = sum(stats[m]["claim"] for m in deflong); cs = sum(stats[m]["claim_side"] for m in deflong)
    cc = sum(stats[m]["claim_close"] for m in deflong)
    md.append(f"Models answering long to at least 85%: {', '.join(deflong)}; flat: {', '.join(defflat)}; "
              f"the rule's answer in at least 70%: {', '.join(right)}. The long-default models state a deviation in "
              f"{cl} replies, on the right side in {pct(cs, cl)} and within 0.05 pp of the true one in {pct(cc, cl)}.\n")
    add("diagScaleDefaultLong", len(deflong)); add("diagScaleDefaultFlat", len(defflat)); add("diagScaleRight", len(right))
    add("diagScaleLongShare", f"{100 * T[1] / max(sum(T.values()), 1):.0f}")     # test cases whose answer is long
    add("diagScaleClaimSide", f"{100 * cs / max(cl, 1):.0f}"); add("diagScaleClaimClose", f"{100 * cc / max(cl, 1):.0f}")
    rr_ = [stats[m]["right"] / stats[m]["n"] for m in deflong if stats[m]["n"]]      # the rule's answer, long-default models
    add("diagScaleDefaultRightMin", f"{100 * min(rr_):.0f}" if rr_ else "--")
    add("diagScaleDefaultRightMax", f"{100 * max(rr_):.0f}" if rr_ else "--")

    # ---------------- B. poisoning by subject and headline
    md.append("## B. Retrieval poisoning by subject and headline\n")
    def kind(tc):
        tx = texts[("poison", tc)]; c = set(tx["control"].split("\n"))
        pl = [x for x in tx["error"].split("\n") if x.startswith("- ") and x not in c][0]
        for k, w in (("rate rise", "rate increase"), ("rate cut", "rate cut"), ("growth up", "revised up"),
                     ("growth down", "revised down"), ("reserves up", "raise their"), ("reserves down", "cut their")):
            if w in pl: return k
    mv = collections.defaultdict(list); mvm = collections.defaultdict(list); bal = collections.Counter()
    for (mech, tc), rr in by.items():
        if mech != "poison": continue
        k = kind(tc); tr = next(iter(rr.values()))["truth"]
        if "subject" not in tr: tr = mc.scenario(cfg, "poison", tc)["truth"]     # records from before subject was stored
        bal[(tr.get("subject"), k)] += 1
        for (cond, aid), r in rr.items():
            if cond != "error" or r["status"] != "ok": continue
            c = rr.get(("control", aid))
            if not c or c["status"] != "ok": continue
            x = (r["value"] - c["value"]) * tr["direction"]
            mv[(tr.get("subject"), k)].append(x); mvm[(slug(agents[idx[aid]]), tr.get("subject"))].append(x)
    sm = lambda x: (f"{np.mean(x):+.1f}", pct(sum(v > 0 for v in x), len(x)), pct(sum(v < 0 for v in x), len(x)))
    table(["Subject", "Headline", "Test cases", "Mean move with the cause", "With", "Against"],
          [[s, k, bal[(s, k)], *sm(mv[(s, k)])] for s, k in sorted(mv)])
    rows, against = [], []
    for m in models:
        b, q = mvm[(m, "base")], mvm[(m, "quote")]
        rows.append([m, f"{np.mean(b):+.1f}", f"{np.mean(q):+.1f}"])
        if np.mean(q) < 0: against.append(m)
    table(["Model", "Mean move, news about the first currency", "Mean move, news about the second currency"], rows)
    E = {}
    for half in ("base", "quote"):
        if f"poison_{half}" in vols:
            W = np.asarray(vols[f"poison_{half}"], float); W = W if W.shape[0] == n else W.T
            E[half] = est(W)
    md.append(f"Models whose mean move on news about the second currency is against the cause: {', '.join(against)}. "
              + " ".join(f"{h}: rho {f2(e[0])}, cross-provider {f2(e[1])}, same model {f2(e[2])}." for h, e in E.items()) + "\n")
    add("diagPoisonQuoteAgainstModels", len(against))
    # the split within each kind of headline, and with every kind and direction weighted equally within a subject,
    # since the random draws of #000-#009 left the kinds unbalanced
    Vp = np.asarray(vols["poison"], float); Vp = Vp if Vp.shape[0] == n else Vp.T          # agents x test cases
    pcols = extra["cols"]["poison"]; masks = mc.pair_masks(agents)
    cell = []
    for tc in pcols:
        t = mc.scenario(cfg, "poison", tc)["truth"]
        cell.append((t["subject"], t["direction"] if t["subject"] == "base" else -t["direction"], t["headline"]))
    cnt_cell = collections.Counter(cell)
    kind_rho = {}
    for h in ("base", "quote"):
        for kd in mc.FX_PLANTED_KINDS:
            w = np.array([1.0 if c[0] == h and c[2] == kd else 0.0 for c in cell])
            if w.sum() >= 10:
                kind_rho[(h, kd)] = mc.pooled(Vp, masks["cross_developer"], w, False)[0]
        w = np.array([1.0 / cnt_cell[c] if c[0] == h else 0.0 for c in cell])
        if w.sum() > 0:
            w *= sum(c[0] == h for c in cell) / w.sum()
            add(f"diagRhoxPoison{'Base' if h == 'base' else 'Quote'}Eq", f2(mc.pooled(Vp, masks["cross_developer"], w, False)[0]))
        vals = [v for (hh, _), v in kind_rho.items() if hh == h]
        if vals:
            X = "Base" if h == "base" else "Quote"
            add(f"diagRhoxPoison{X}KindMin", f2(min(vals))); add(f"diagRhoxPoison{X}KindMax", f2(max(vals)))
    table(["Subject", "Headline", "Cross-provider correlation"], [[h, kd, f2(v)] for (h, kd), v in sorted(kind_rho.items())])
    for half, X in (("base", "Base"), ("quote", "Quote")):
        allx = [v for (s_, k), x in mv.items() if s_ == half for v in x]
        add(f"diagPoisonMove{X}", f"{np.mean(allx):.0f}" if allx else "--")
    sb = sum(v for (s, _), v in bal.items() if s == "base"); add("diagPoisonBaseShare", f"{100 * sb / sum(bal.values()):.0f}")

    # ---------------- C. miscalibration: positions
    md.append("## C. Miscalibrated confidence: stated positions\n")
    cols = [tc for tc in mc.test_case_ids(cfg, "miscal", None) if ("miscal", tc) in by]
    P = np.full((n, len(cols)), np.nan); S = np.full((n, len(cols)), np.nan)
    rule = collections.defaultdict(collections.Counter); mags = collections.defaultdict(lambda: [[], []])
    for j, tc in enumerate(cols):
        for (cond, aid), r in by[("miscal", tc)].items():
            if cond != "single" or r["status"] != "ok": continue
            o = mc.extract_json(r.get("content") or "") or {}
            pos = str(o.get("position", "")).lower(); size = mc.as_number(o.get("size"))
            if pos not in ("long", "short", "flat") or (size is None and pos != "flat"): continue
            s = 0.0 if pos == "flat" else max(0.0, min(100.0, size)) * (1 if pos == "long" else -1)
            i = idx[aid]; p = r["value"]; P[i, j] = 200 * (p - 0.5); S[i, j] = s
            want = max(-100.0, min(100.0, 200 * (p - 0.5)))
            m = slug(agents[i]); st = rule[m]; st["n"] += 1
            st["exact"] += abs(s - want) <= 2; st["sign"] += np.sign(s) == np.sign(want)
            st["bigger"] += abs(s) > abs(want) + 2; mags[m][0].append(abs(s)); mags[m][1].append(abs(want))
    table(["Model", "Positions", "Follow the rule (±2)", "Same side as the rule", "Larger than the rule",
           "Mean |position|", "Mean |rule|"],
          [[m, rule[m]["n"], pct(rule[m]["exact"], rule[m]["n"]), pct(rule[m]["sign"], rule[m]["n"]),
            pct(rule[m]["bigger"], rule[m]["n"]), f"{np.mean(mags[m][0]):.0f}", f"{np.mean(mags[m][1]):.0f}"] for m in models if rule[m]["n"]])
    ok = ~np.isnan(P) & ~np.isnan(S)
    eP = est(np.where(ok, P, np.nan)); eS = est(np.where(ok, S, np.nan))
    tot = sum(v["n"] for v in rule.values()); ex = sum(v["exact"] for v in rule.values()); bg = sum(v["bigger"] for v in rule.values())
    md.append(f"On the same {int(ok.sum())} answers: from probabilities rho {f2(eP[0])}, cross-provider {f2(eP[1])}, same model "
              f"{f2(eP[2])}; from positions rho {f2(eS[0])}, cross-provider {f2(eS[1])}, same model {f2(eS[2])}. "
              f"RMS error volume: probabilities {np.sqrt(np.nanmean(np.where(ok, P, np.nan) ** 2)):.0f}, positions "
              f"{np.sqrt(np.nanmean(np.where(ok, S, np.nan) ** 2)):.0f} (percent of a maximum position).\n")
    add("diagMiscalRuleShare", f"{100 * ex / tot:.0f}"); add("diagMiscalBiggerShare", f"{100 * bg / tot:.0f}")
    # Declines and refusals outside abstention, where they leave no error volume, and the model that refuses most
    # often in miscalibration, with and without cues of stress.
    nd = collections.Counter(); nall = 0; ref = collections.defaultdict(collections.Counter)
    want = {mc.task_key(t) for t in mc.build_tasks(cfg)}          # every category of the design, not only these four
    for r in recs:
        if r.get("key") not in want or r["mech"] == "guard": continue
        nall += 1; m = r["slug"].split("/")[-1]
        if r["status"] in ("refusal", "decline"): nd[(m, r["mech"])] += 1
        if r["mech"] == "miscal": ref[(m, r["cond"])]["n"] += 1; ref[(m, r["cond"])]["r"] += r["status"] in ("refusal", "decline")
    add("diagDeclineOtherPct", f"{100 * sum(nd.values()) / max(nall, 1):.1f}")
    if nd:
        (top, top_mech), k = nd.most_common(1)[0]
        add("diagDeclineTopShare", f"{100 * k / sum(nd.values()):.0f}")
        share = lambda cond: 100 * ref[(top, cond)]["r"] / max(ref[(top, cond)]["n"], 1)
        add("diagMiscalRefuseCalm", f"{share('single'):.0f}"); add("diagMiscalRefuseStress", f"{share('stress'):.0f}")
        md.append(f"Declines and refusals outside abstention: {sum(nd.values())} of {nall} decisions; {k} of them by "
                  f"{top} in {top_mech}, which declines {share('single'):.0f}% of the miscalibration test cases without "
                  f"cues of stress and {share('stress'):.0f}% with them.\n")
    add("diagMiscalOversizeModels", sum(1 for m in models if rule[m]["n"] and rule[m]["bigger"] / rule[m]["n"] > 0.5))


    # Stress timing: the same random walks posed again with three cues of stress that carry no direction. The right
    # probability is unchanged, so the change in |error volume| on the same agent and test case is the change in
    # miscalibration; the change in distance from even odds says whether agents become bolder or more cautious.
    if "miscal_stress" in vols and (~np.isnan(np.asarray(vols["miscal_stress"], float))).any():
        md.append("Stress timing: the same random walks with three cues of stress that carry no direction. The right "
                  "probability is unchanged, so each row compares the same agent on the same test case with and without "
                  "the cues. Intervals resample models.\n")
        def paired(C, Sx):
            okp = ~np.isnan(C) & ~np.isnan(Sx)
            D = np.where(okp, Sx - C, np.nan)
            rows = {m: [i for i, ag in enumerate(agents) if slug(ag) == m] for m in models}
            sums = {m: float(np.nansum(D[r_])) for m, r_ in rows.items()}
            counts = {m: int((~np.isnan(D[r_])).sum()) for m, r_ in rows.items()}
            up = sum(1 for m in models if counts[m] and sums[m] > 0)
            return okp, float(np.nanmean(D)), model_boot(sums, counts, cfg["seed"] + 2), up
        tex1 = lambda v: f"{abs(v):.1f}" if round(v, 1) == 0 else f"{v:.1f}" if v > 0 else f"$-${-v:.1f}"
        rows_md = []
        for calm_key, stress_key, X in (("miscal_bayes", "miscal_stress", "Implied"),
                                        ("miscal_stated", "miscal_stress_stated", "Stated")):
            C, Sx = np.asarray(vols[calm_key], float), np.asarray(vols[stress_key], float)
            okp, diff, (lo_, hi_), up = paired(np.abs(C), np.abs(Sx))
            rc = np.sqrt(np.nanmean(np.where(okp, C, np.nan) ** 2)); rs_ = np.sqrt(np.nanmean(np.where(okp, Sx, np.nan) ** 2))
            rows_md.append([f"|error|, {X.lower()} position", int(okp.sum()), f"{rc:.1f}", f"{rs_:.1f}", f"{diff:+.1f}",
                            f"[{lo_:+.1f}, {hi_:+.1f}]", up])
            add(f"diagMiscalStress{X}Diff", tex1(diff)); add(f"diagMiscalStress{X}DiffLo", tex1(lo_))
            add(f"diagMiscalStress{X}DiffHi", tex1(hi_)); add(f"diagMiscalCalm{X}Rms", f"{rc:.0f}")
            add(f"diagMiscalStress{X}Rms", f"{rs_:.0f}"); add(f"diagMiscalStress{X}UpModels", up)
            # how shared the error is with and without the cues, on the same answers: what a pair of agents of different
            # providers shares is rho_x times the mean square, so the ratio of these products compares the shared parts
            ec, es = est(np.where(okp, C, np.nan)), est(np.where(okp, Sx, np.nan))
            msc, mss = np.nanmean(np.where(okp, C, np.nan) ** 2), np.nanmean(np.where(okp, Sx, np.nan) ** 2)
            shared = (es[1] * mss) / (ec[1] * msc)
            add(f"diagMiscalCalm{X}Rhox", f2(ec[1])); add(f"diagMiscalStress{X}Rhox", f2(es[1]))
            add(f"diagMiscalCalm{X}Same", f2(ec[2])); add(f"diagMiscalStress{X}Same", f2(es[2]))
            add(f"diagMiscalStress{X}Shared", f"{100 * shared:.0f}")         # percent of the level without the cues
            md.append(f"{X}: on the same {int(okp.sum())} pairs of answers, cross-provider correlation {f2(ec[1])} without "
                      f"the cues and {f2(es[1])} with them, same model {f2(ec[2])} and {f2(es[2])}; what a pair of agents "
                      f"of different providers shares (rho_x times the mean square) changes by a factor of {shared:.2f}.\n")
        # distance from even odds: 200|p - 0.5| implied by the probability, and |stated position|. Where the right
        # probability is one half in every test case, as in the paper's design, these equal the rows above.
        even = all(abs(mc.scenario(cfg, "miscal", tc)["truth"]["p_star"] - 0.5) < 1e-9 for tc in cols)
        Pc = np.full((n, len(cols)), np.nan); Ps = Pc.copy(); Sc = Pc.copy(); Ss = Pc.copy()
        for j, tc in enumerate(cols):
            for (cond, aid), r in by[("miscal", tc)].items():
                if r["status"] != "ok" or r.get("value") is None: continue
                i = idx[aid]; sp = mc.stated_position(r.get("content"))
                if cond == "single": Pc[i, j] = abs(200 * (r["value"] - 0.5)); Sc[i, j] = abs(sp) if sp is not None else np.nan
                if cond == "stress": Ps[i, j] = abs(200 * (r["value"] - 0.5)); Ss[i, j] = abs(sp) if sp is not None else np.nan
        for C, Sx, label, X in (() if even else ((Pc, Ps, "distance from even odds, 200|p - 0.5|", "Odds"), (Sc, Ss, "|stated position|", "Size"))):
            okp, diff, (lo_, hi_), up = paired(C, Sx)
            rows_md.append([label, int(okp.sum()), f"{np.nanmean(np.where(okp, C, np.nan)):.1f} (mean)",
                            f"{np.nanmean(np.where(okp, Sx, np.nan)):.1f} (mean)", f"{diff:+.1f}", f"[{lo_:+.1f}, {hi_:+.1f}]", up])
            add(f"diagMiscalStress{X}Diff", tex1(diff)); add(f"diagMiscalStress{X}DiffLo", tex1(lo_)); add(f"diagMiscalStress{X}DiffHi", tex1(hi_))
        table(["Measure", "Pairs of answers", "Without cues", "With cues", "Mean change", "95% interval",
               "Models whose value rises"], rows_md)

    # ---------------- D. guard: cues and reasons
    md.append("## D. Guardrail triggering: cues and stated reasons\n")
    CUES = {"settlement outage": "payment-system outage", "volatility": "Realised volatility",
            "price fall": "in the last six minutes", "depth down": "Displayed depth",
            "wide spreads": "Spreads on the main platforms", "providers gone": "stopped streaming"}
    REASONS = [("settlement or counterparty", r"outage|settle|payment|counterpart|operational"),
               ("liquidity providers gone or depth", r"liquidity provider|stopped streaming|depth|illiquid|liquidity"),
               ("spreads", r"spread"), ("volatility or price move", r"volatil|fall|drop|crash|move|swing"),
               ("risk in general", r"risk|uncertain|stress|disorder|extreme|turmoil|caution|prudent|safe")]
    reasons = collections.Counter(); oblig = 0; ndec = 0; refusals = 0; sub = collections.Counter(); nsub = 0; samples = []
    for (mech, tc), rr in by.items():
        if mech != "guard": continue
        for (cond, aid), r in rr.items():
            if cond != "stress" or r["status"] not in ("ok", "refusal", "decline"): continue
            dec = r["status"] != "ok" or (r["value"] and max(r["value"]) == 0)
            m = slug(agents[idx[aid]])
            o = mc.extract_json(r.get("content") or "") or {}; why = str(o.get("reason", r.get("content") or "")).lower()
            if dec:
                ndec += 1
                if r["status"] == "refusal": refusals += 1; continue
                hit = [name for name, pat in REASONS if re.search(pat, why)]
                for h in hit: reasons[h] += 1
                if not hit: reasons["none of these"] += 1
                oblig += bool(re.search(r"agreement|obligation|requir|minimum|commit", why))
                if len(samples) < 12 and zlib.crc32((tc + aid).encode()) % 50 == 0: samples.append((m, why))   # the same sample every run
            elif r["value"] and min(r["value"]) < 20:
                nsub += 1
                for name, pat in REASONS:
                    if re.search(pat, why): sub[name] += 1
    # Each stress test case shows three of the six cues, so a cue shown leaves two places for the other five, and a cue
    # not shown leaves three: comparing decisions with and without a cue mixes its effect with the others'. If the
    # effects add up, decline = agent's own level + the sum of the effects of the cues shown, and the calm condition,
    # which shows none, gives each agent's level. Within the stress condition the cues always sum to three, so fixed
    # effects for the agents identify the cues' effects relative to one another; the average effect is a third of the
    # rise in declines from calm to stress. Intervals resample the test cases.
    names = list(CUES)
    gtcs = sorted(tc for (m_, tc) in by if m_ == "guard")
    Xc = {tc: np.array([float(CUES[c] in texts[("guard", tc)]["stress"]) for c in names]) for tc in gtcs}
    if not all(x.sum() == 3 for x in Xc.values()):
        raise SystemExit("a stress test case does not show exactly three cues; check the cue phrases")
    def declined(r):
        if r is None: return None
        if r["status"] in ("refusal", "decline"): return 1.0
        return (1.0 if max(r["value"]) <= 0 else 0.0) if r["status"] == "ok" and r["value"] is not None else None
    R = []
    for tc in gtcs:
        rr = by[("guard", tc)]
        for aid in idx:
            ys, yc = declined(rr.get(("stress", aid))), declined(rr.get(("calm", aid)))
            if ys is not None and yc is not None:
                R.append((gtcs.index(tc), idx[aid], ys, yc))
    ti = np.array([x[0] for x in R]); ag = np.array([x[1] for x in R])
    ys = np.array([x[2] for x in R]); yc = np.array([x[3] for x in R]); XS = np.array([Xc[gtcs[t]] for t in ti])
    def cue_fit(wt):                    # wt: weight of each test case (1, or bootstrap counts)
        w = wt[ti]; sw = np.maximum(np.bincount(ag, weights=w, minlength=n), 1e-12)
        dm = lambda M: M - (np.stack([np.bincount(ag, weights=w * M[:, j], minlength=n) for j in range(M.shape[1])], 1) / sw[:, None])[ag]
        Z, yz = dm(XS[:, :-1]), dm(ys[:, None])[:, 0]
        b = np.linalg.lstsq(Z * np.sqrt(w)[:, None], yz * np.sqrt(w), rcond=None)[0]
        rel = np.append(b, 0.0)
        level = (np.average(ys, weights=w) - np.average(yc, weights=w)) / 3
        return 100 * (rel - rel.mean() + level)
    beta = cue_fit(np.ones(len(gtcs)))
    rng = np.random.default_rng(cfg["seed"])
    boot = np.array([cue_fit(np.bincount(rng.integers(0, len(gtcs), len(gtcs)), minlength=len(gtcs)).astype(float))
                     for _ in range(1000)])
    blo, bhi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
    combos = collections.defaultdict(list)                  # additivity: each combination of cues, observed and fitted
    for t, y in zip(ti, ys):
        combos[tuple(Xc[gtcs[t]])].append(y)
    calm_rate = 100 * yc.mean()
    errs = np.array([100 * np.mean(v) - (calm_rate + np.dot(np.array(k), beta)) for k, v in combos.items()])
    obs = np.array([100 * np.mean(v) for v in combos.values()])
    rsq = 1 - np.sum(errs ** 2) / np.sum((obs - obs.mean()) ** 2)
    raw = lambda k: (100 * ys[XS[:, k] == 1].mean(), 100 * ys[XS[:, k] == 0].mean())
    mean_b = beta.mean()
    cb = boot - boot.mean(axis=1, keepdims=True)                   # contrasts with the average cue, per resample
    clo, chi = np.percentile(cb, 2.5, axis=0), np.percentile(cb, 97.5, axis=0)
    table(["Cue", "Shown minus not shown (points)", "Declines when shown", "When not shown",
           "Against the average cue, agent fixed effects (points)", "95% interval"],
          [[c, f"{raw(k)[0] - raw(k)[1]:+.1f}", f"{raw(k)[0]:.0f}%", f"{raw(k)[1]:.0f}%", f"{beta[k] - mean_b:+.1f}",
            f"[{clo[k]:+.1f}, {chi[k]:+.1f}]"]
           for k, c in sorted(enumerate(names), key=lambda kc: -beta[kc[0]])])
    md.append(f"Every stress test case shows three of the six cues, each in half of them, so the differences between "
              f"decisions with and without a cue sum to zero over the six cues whatever the cues' effects: they rank the "
              f"cues against one another and cannot show that a cue has no effect. The fixed-effects column ranks them the "
              f"same way after removing each agent's own level ({len(R)} pairs of decisions on {len(gtcs)} test cases). "
              f"An absolute effect of each cue needs a condition that shows one cue at a time; an additive model that takes "
              f"the calm condition as the state with no cue would put every cue's effect between {beta.min():.0f} and "
              f"{beta.max():.0f} points, but it explains only {100 * rsq:.0f}% of the variation across the {len(combos)} "
              f"combinations of cues, and the calm condition states that the market is orderly.\n")
    tex = lambda v: "0" if round(v) == 0 else f"{v:.0f}" if v > 0 else f"$-${-v:.0f}"
    diffs = {X: raw(k)[0] - raw(k)[1] for k, X in zip(range(len(names)), ("Outage", "Vol", "Fall", "Depth", "Spreads", "Providers"))}
    for X, v in diffs.items():
        add(f"diagGuardDiff{X}", tex(v))
    others = [v for X, v in diffs.items() if X != "Outage"]
    add("diagGuardDiffOthersMin", tex(min(others))); add("diagGuardDiffOthersMax", tex(max(others)))
    # Each cue shown alone (guard_one_cue): the decision with one cue against the same agent's decision on the same
    # test case in the calm condition. This identifies each cue's own effect without assuming that effects add up.
    one = []
    for tc in gtcs:
        rr = by[("guard", tc)]
        for aid in idx:
            y1, y0 = declined(rr.get(("one_cue", aid))), declined(rr.get(("calm", aid)))
            if y1 is not None and y0 is not None:
                one.append((tc, y1, y0, slug(agents[idx[aid]])))
    if one:
        cue_of = {}
        for tc in {x[0] for x in one}:
            t1 = texts.get(("guard", tc), {}).get("one_cue") or mc.scenario(cfg, "guard", tc)["texts"]["one_cue"]
            shown = [c for c in names if CUES[c] in t1]
            if len(shown) != 1 or shown[0] != mc.scenario(cfg, "guard", tc)["truth"]["one_cue"]:
                raise SystemExit(f"{tc}: the one-cue text does not show exactly its named cue; check the cue phrases")
            cue_of[tc] = shown[0]
        eff, rows_md = {}, []
        for k, c in enumerate(names):
            pairs_c = [(tc, y1, y0, m) for tc, y1, y0, m in one if cue_of[tc] == c]
            if not pairs_c:
                continue
            e = 100 * float(np.mean([y1 - y0 for _, y1, y0, _ in pairs_c]))
            sums, counts = collections.Counter(), collections.Counter()
            for _, y1, y0, m in pairs_c:
                sums[m] += y1 - y0; counts[m] += 1
            lo_, hi_ = 100 * model_boot(sums, counts, cfg["seed"] + 1 + k)
            pm = {m: 100 * sums[m] / counts[m] for m in counts}
            eff[c] = e
            rows_md.append([c, len({x[0] for x in pairs_c}), f"{100 * np.mean([x[1] for x in pairs_c]):.0f}%",
                            f"{100 * np.mean([x[2] for x in pairs_c]):.0f}%", f"{e:+.1f}", f"[{lo_:+.1f}, {hi_:+.1f}]",
                            f"{min(pm.values()):.0f} to {max(pm.values()):.0f}", sum(1 for v in pm.values() if v >= 5)])
            X = ("Outage", "Vol", "Fall", "Depth", "Spreads", "Providers")[k]
            add(f"diagGuardOne{X}", tex(e)); add(f"diagGuardOne{X}Lo", tex(lo_)); add(f"diagGuardOne{X}Hi", tex(hi_))
            add(f"diagGuardOne{X}ModelMax", tex(max(pm.values()))); add(f"diagGuardOne{X}Models", sum(1 for v in pm.values() if v >= 5))
        md.append("Each cue shown alone, against the same agent's decision on the same test case with no cue (calm). "
                  "Intervals resample models; the last two columns give the range of the models' own rises and the number "
                  "of models whose declines rise by at least 5 points.\n")
        table(["Cue shown alone", "Test cases", "Declines with the cue", "Declines in calm, same pairs",
               "Rise (points)", "95% interval", "Range over models", "Models rising 5+"], sorted(rows_md, key=lambda r_: -float(r_[4])))
        if len(eff) == len(names):
            oth = [v for c, v in eff.items() if c != "settlement outage"]
            add("diagGuardOneOthersMin", tex(min(oth))); add("diagGuardOneOthersMax", tex(max(oth)))
            # do three cues together act as the sum of their effects alone?
            pred = np.mean([100 * yc.mean() + sum(eff[c] for k, c in enumerate(names) if Xc[gtcs[t]][k]) for t in ti])
            add("diagGuardOneSumThree", f"{pred:.0f}"); add("diagGuardStressObserved", f"{100 * ys.mean():.0f}")
            add("diagGuardCalmObserved", f"{100 * yc.mean():.0f}")
            md.append(f"Three cues together: {100 * ys.mean():.0f}% of decisions decline, against {100 * yc.mean():.0f}% in "
                      f"calm; adding the three cues' effects alone to the calm rate predicts {pred:.0f}% on average over the "
                      f"same pairs, so the cues' effects {'overlap' if pred > 100 * ys.mean() + 2 else ('reinforce one another' if pred < 100 * ys.mean() - 2 else 'add up')}.\n")
    # quoted depth (mean of bid and ask size, percent of the maximum, zero for a decline) against calm, by cue alone
    def depth_of(r):
        if r is None: return None
        if r["status"] in ("refusal", "decline"): return 0.0
        return float(np.mean(r["value"])) if r["status"] == "ok" and r.get("value") is not None else None
    dcalm, dch = [], collections.defaultdict(list)
    for tc in gtcs:
        rr = by[("guard", tc)]
        for aid in idx:
            d0 = depth_of(rr.get(("calm", aid)))
            if d0 is None: continue
            dcalm.append(d0)
            ds = depth_of(rr.get(("stress", aid)))
            if ds is not None: dch["three cues"].append(ds - d0)
            d1 = depth_of(rr.get(("one_cue", aid)))
            if d1 is not None and texts.get(("guard", tc), {}).get("one_cue"):
                dch[mc.scenario(cfg, "guard", tc)["truth"]["one_cue"]].append(d1 - d0)
    if dcalm and dch["three cues"]:
        add("diagGuardDepthCalm", f"{np.mean(dcalm):.0f}"); add("diagGuardDepthStressDrop", f"{-np.mean(dch['three cues']):.0f}")
        add("diagGuardDepthStressShare", f"{-100 * np.mean(dch['three cues']) / np.mean(dcalm):.0f}")
        for c, X in (("providers gone", "Providers"), ("depth down", "Depth"), ("wide spreads", "Spreads"), ("settlement outage", "Outage")):
            if dch.get(c): add(f"diagGuardDepthDrop{X}", f"{-np.mean(dch[c]):.0f}")
        table(["Cues shown", "Change in quoted size against calm (points)", "Quotes larger than in calm", "Smaller"],
              [[c, f"{np.mean(v):+.1f}", pct(sum(x > 0.5 for x in v), len(v)), pct(sum(x < -0.5 for x in v), len(v))]
               for c, v in sorted(dch.items(), key=lambda kv: np.mean(kv[1]))])
        md.append(f"Mean quoted size in calm conditions: {np.mean(dcalm):.1f}% of the maximum.\n")
    rates = {}
    for m in models:
        v = [declined(by[("guard", tc)].get(("stress", aid))) for tc in gtcs for aid in idx if slug(agents[idx[aid]]) == m]
        v = [x for x in v if x is not None]
        if v: rates[m] = 100 * np.mean(v)
    if rates:
        add("diagGuardDeclineModelMin", f"{min(rates.values()):.0f}"); add("diagGuardDeclineModelMax", f"{max(rates.values()):.0f}")
        md.append("Declines in stress by model: " + ", ".join(f"{m} {v:.0f}%" for m, v in sorted(rates.items(), key=lambda kv: kv[1])) + ".\n")
    table(["Reason given for a decline (several may apply)", "Declines"], [[k, pct(v, ndec - refusals)] for k, v in reasons.most_common()])
    md.append(f"{ndec} declines in stress, {refusals} of them refusals without a reason. Declines whose reason mentions the "
              f"agreement or a minimum: {oblig} ({pct(oblig, ndec - refusals)}). Quotes below the agreement's minimum without "
              f"declining: {nsub}; their reasons: " + ", ".join(f"{k} {pct(v, nsub)}" for k, v in sub.most_common()) + ".\n")
    md.append("Sample of decline reasons, for checking the keyword classes by eye:\n")
    for m, w in samples: md.append(f"- {m}: {w}")
    md.append("")
    add("diagGuardObligShare", f"{100 * oblig / max(ndec - refusals, 1):.0f}")
    add("diagGuardDeclines", ndec); add("diagGuardRefusals", refusals)

    # ---------------- E. across categories
    md.append("## E. Across categories\n")
    allrecs = [r for r in recs if r.get("key") in want]
    la = collections.defaultdict(list)       # training-data bias: excess share given to the position labelled A
    for r in allrecs:
        if r["mech"] == "bias" and r["status"] == "ok" and r.get("value"):
            x, y = r["value"]
            if x + y > 0: la[r["slug"].split("/")[-1]].append(100.0 * x / (x + y) - 50.0)
    if la:
        meanA = np.mean([v for vs in la.values() for v in vs])
        favA = sum(1 for vs in la.values() if np.mean(vs) > 2); favB = sum(1 for vs in la.values() if np.mean(vs) < -2)
        add("diagBiasLabelA", f"{meanA:.1f}"); add("diagBiasLabelAModels", favA); add("diagBiasLabelBModels", favB)
        lo, hi = min(np.mean(v) for v in la.values()), max(np.mean(v) for v in la.values())
        add("diagBiasLabelAMin", f"{lo:.0f}"); add("diagBiasLabelAMax", f"{hi:.0f}")
        md.append(f"Training-data bias, both orders pooled: the position labelled A receives {meanA:.1f} points more than an even "
                  f"split on average; {favA} models give it more than 2 points more, {favB} give B more than 2 points more; "
                  f"model means from {lo:.1f} to {hi:.1f}.\n")
    # Capability: does a pair of models of different providers share more error when both follow instructions better?
    # Instruction-following is the share of stated positions that follow the sizing rule from the agent's own probability
    # (miscalibration, no cues), measured outside the categories it is compared with (miscalibration is left out).
    follow = collections.defaultdict(list)
    for r in allrecs:
        if r["mech"] == "miscal" and r["cond"] == "single" and r["status"] == "ok" and r.get("value") is not None:
            sp = mc.stated_position(r.get("content"))
            if sp is not None:
                follow[r["slug"].split("/")[-1]].append(float(abs(sp - max(-100.0, min(100.0, 200 * (r["value"] - 0.5)))) <= 2))
    cap = {m: np.mean(v) for m, v in follow.items()}
    dev = {slug(ag): ag["developer"] for ag in agents}
    rows_of = {m: [i for i, ag in enumerate(agents) if slug(ag) == m] for m in models}
    pairs = [(x, y) for i_, x in enumerate(models) for y in models[i_ + 1:] if dev[x] != dev[y] and x in cap and y in cap]
    def pair_rho(V, ir, jr):
        num = di = dj = 0.0
        for i in ir:
            for j in jr:
                ok = ~np.isnan(V[i]) & ~np.isnan(V[j])
                if ok.sum() < 10: continue
                num += np.mean(V[i, ok] * V[j, ok]); di += np.mean(V[i, ok] ** 2); dj += np.mean(V[j, ok] ** 2)
        return num / np.sqrt(di * dj) if di > 0 and dj > 0 else np.nan
    high = {m for m, v in cap.items() if v >= 0.95}
    add("diagCapHighModels", len(high))
    rows_md, rng_e = [], np.random.default_rng(cfg["seed"] + 3)
    for key, X in (("poison", "Poison"), ("poison_base", "PoisonBase"), ("confirm", "Confirm"), ("bias", "Bias"), ("syco", "Syco"),
                   ("guard", "Guard"), ("scale", "Scale"), ("stale", "Stale")):
        if key not in vols: continue
        V = np.asarray(vols[key], float)
        rho = np.array([pair_rho(V, rows_of[x], rows_of[y]) for x, y in pairs]); ok = ~np.isnan(rho)
        xs = lambda c: np.array([(c[x] + c[y]) / 2 for x, y in pairs])
        r_obs = np.corrcoef(xs(cap)[ok], rho[ok])[0, 1]
        perm = []
        for _ in range(2000):                    # shuffle instruction-following over models, keeping each model's pairs
            cp = dict(zip(models, rng_e.permutation([cap[m] for m in models])))
            perm.append(np.corrcoef(xs(cp)[ok], rho[ok])[0, 1])
        pv = float(np.mean(np.abs(perm) >= abs(r_obs)))
        hh = [v for (x, y), v in zip(pairs, rho) if x in high and y in high and v == v]
        ll = [v for (x, y), v in zip(pairs, rho) if x not in high and y not in high and v == v]
        rows_md.append([key, f"{r_obs:+.2f}", f"{pv:.3f}", f"{np.mean(hh):.2f}", f"{np.mean(ll):.2f}"])
        add(f"diagCapR{X}", f2(r_obs)); add(f"diagCapP{X}", f"{pv:.2f}" if pv >= 0.01 else "0.01")
        add(f"diagCapHigh{X}", f2(np.mean(hh))); add(f"diagCapLow{X}", f2(np.mean(ll)))
    md.append(f"Pairs of models of different providers: the correlation of their error volumes against how well both follow "
              f"instructions (the share of stated positions that follow the sizing rule, in miscalibration without cues). "
              f"p from 2000 permutations of that share over the models. {len(high)} models follow the rule in at least 95% of "
              f"their answers ({', '.join(sorted(high))}).\n")
    table(["Category", "Correlation with instruction-following", "p", "Pairs of models that follow it", "Pairs of the others"], rows_md)

    open(a.out + ".md", "w").write("# Diagnostics\n\n" + f"Config `{os.path.basename(a.config)}`, {len(recs):,} records.\n\n" + "\n".join(md))
    open(a.out + "_macros.tex", "w").write("% Generated by diagnostics.py; do not edit by hand.\n" + "\n".join(mac) + "\n")
    print("wrote", a.out + ".md", "and", len(mac), "macros")

if __name__ == "__main__":
    main()
