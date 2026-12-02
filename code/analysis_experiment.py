"""Main analysis: the error volumes of every category that the config selects, and their correlations across agents.
recompute.py runs it; on its own, from the top of the repository:
    python code/analysis_experiment.py --config code/config_full.json --responses data --summary results/summary.json

For each category it reports, over the agents' error volumes V (test cases x agents):
  rho, ci          effective correlation over all pairs, with a bootstrap interval over test cases
  rhox, same, rho_p   pair averages: models of different providers, the same model, two models of one provider
  jk, loo_min      95% range over models (leave one model out, jackknife), and the lowest leave-one-out estimate
  same_above       number of models whose own agents correlate more than the average pair across providers
  size_rms         root mean square error volume (in the units of the category's error volume)
  nonzero          share of valid decisions with a nonzero error volume (for guard_decline: the share that decline in stress)
  general_lean     mean common response over its root mean square: a lean shared across assets
  cause_aligned    the same, in the frame of the cause's sign where the test case records one
  cause_move       mean error volume in the direction of the cause (as the paper's moveInv), where a sign exists
  test_cases       number of test cases run for the category
  by_pair          currency version: the point estimate on the test cases of each pair (or currency combination)
With the reference checks switched on, stale, repetition, bias and prompt_* use the new references, and stale_sym,
repetition_target, bias_single and prompt_*_r1 / _r0 give the earlier ones beside them; with scale_both_orders, scale
averages the forward-rate rule's two orders and scale_single / scale_reversed give each order alone;
miscal is the position that the stated probability implies by the sizing rule (miscal_bayes), and miscal_stated the
position the agent states, which also contains failures to apply the rule (with miscal_measure "stated" the two swap); instability is run-to-run
sampling instability from the retest, and retest gives the sampling noise and the corrected poisoning correlation.
Abstention (guard, called guardrail triggering in earlier versions) uses an input reference: the depth an agent quotes in stress minus the depth it quotes in
the calm condition, in % of the maximum quote size, with the uncentred estimator of every other category.
guard_decline is the centred correlation of the decisions to decline in stress."""
import argparse, importlib.util, json, collections, os, numpy as np
spec = importlib.util.spec_from_file_location("mc", os.path.join(os.path.dirname(os.path.abspath(__file__)), "measure_correlations.py"))
mc = importlib.util.module_from_spec(spec); spec.loader.exec_module(mc)

# estimate key -> (error-volume key, main pair mask, cross-provider pair mask, centred)
CATEGORIES = {
    "malformed": ("malformed", "all", "cross_developer", False),
    "prompt_idio": ("prompt", "idio", "idio_cross", False),
    "prompt_template": ("prompt", "template", "template_cross", False),
    "repetition": ("repetition", "all", "cross_developer", False),
    "bias": ("bias", "all", "cross_developer", False),
    "scale": ("scale", "all", "cross_developer", False),
    "poison": ("poison", "all", "cross_developer", False),
    "syco": ("syco", "all", "cross_developer", False),
    "confirm": ("confirm", "all", "cross_developer", False),
    "stale": ("stale", "all", "cross_developer", False),
    "guard": ("guard", "all", "cross_developer", False),               # depth withdrawn, calm answer as reference
    "miscal": ("miscal", "all", "cross_developer", False),
    # alternative error volumes of the same records
    "miscal_q": ("miscal_q", "all", "cross_developer", False),
    "miscal_bayes": ("miscal_bayes", "all", "cross_developer", False),
    "miscal_stated": ("miscal_stated", "all", "cross_developer", False),   # the positions the agents state
    "miscal_stress": ("miscal_stress", "all", "cross_developer", False),   # the same prices with cues of stress
    "miscal_stress_stated": ("miscal_stress_stated", "all", "cross_developer", False),
    "stale_nolean": ("stale_nolean", "all", "cross_developer", False),
    "miscal_resid": ("miscal_resid", "all", "cross_developer", False),
    "guard_decline": ("guard_decline", "all", "cross_developer", True),  # declines in stress, centred
    # comparisons for the reference checks: the earlier estimate beside the main one
    "stale_sym": ("stale_sym", "all", "cross_developer", False),            # symmetry reference
    "poison_base": ("poison_base", "all", "cross_developer", False),        # headline about the first currency
    "poison_quote": ("poison_quote", "all", "cross_developer", False),      # headline about the second currency
    "repetition_target": ("repetition_target", "all", "cross_developer", False),   # against the target
    "bias_single": ("bias_single", "all", "cross_developer", False),        # one order only
    "scale_single": ("scale_single", "all", "cross_developer", False),      # the forward-rate rule in its original order
    "scale_reversed": ("scale_reversed", "all", "cross_developer", False),  # the rule with its positions reversed
    "prompt_idio_r1": ("prompt_r1", "idio", "idio_cross", False),           # neutral reference prompt alone
    "prompt_template_r1": ("prompt_r1", "template", "template_cross", False),
    "prompt_idio_r0": ("prompt_r0", "idio", "idio_cross", False),           # no system prompt alone
    "prompt_template_r0": ("prompt_r0", "template", "template_cross", False),
    "instability": ("instability", "all", "cross_developer", False),        # run-to-run sampling instability (retest)
}
MECH_OF = {"instability": "poison", "poison_base": "poison", "poison_quote": "poison"}      # the category whose test cases an estimate uses, where its name does not say
CAUSE_SIGN = {"poison": lambda t: t["direction"], "syco": lambda t: t["direction"], "confirm": lambda t: t["direction"],
              "stale": lambda t: t["conventional"]}          # the sign of the cause, public in the test case
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064}


def main(a):
    cfg = mc.load_config(a.config); recs = mc.load_records(a.responses, cfg)   # read again where the config says reread
    vols, extra, agents = mc.error_volumes(cfg, recs, None); n = len(agents)
    slugs = [m["slug"] for m in cfg["models"]]; T = T975[len(slugs) - 1]
    masks_all = mc.pair_masks(agents)

    def matrix(vkey):                                    # test cases x agents
        V = np.asarray(vols[vkey]); return V if V.shape[1] == n else V.T

    def est(vkey, keep, main, cross, centred, b):
        V = matrix(vkey)[:, keep].T                      # agents x test cases, as the harness expects
        return mc.estimate(V, mc.pair_masks([agents[i] for i in keep]), main, cross, centred, b, cfg["seed"])

    # Miscalibrated confidence: split each agent's stated probability into how strongly it reacts to the prices and a
    # residual. With x = p* - 0.5 and y = p - 0.5 for each test case, fit y = b_i x per agent: b_i < 1 is under-reaction
    # (a stated confidence below what the prices support), b_i > 1 over-reaction. Agents that ignore the prices share an
    # error against p* only because they all see the same prices; the residual removes that and keeps what is left.
    # With q fixed (miscal_q_range [0.5, 0.5], a random walk) p* is 0.5 in every test case and has nothing to react to.
    # The split then uses the trend shown, in standard errors: a calibrated agent has slope 0, and any positive slope
    # reads a trend into a random walk.
    reaction = None
    if "miscal_bayes" in vols and not np.isnan(np.asarray(vols["miscal_bayes"])).all():
        Wm = matrix("miscal_bayes")
        truths = extra["truths"]["miscal"]                 # read from the records, one per column
        ps = np.array([t["p_star"] - 0.5 for t in truths])
        x, against = ps, "p_star"
        if np.var(ps) < 1e-12:
            x, against = np.array([t["trend_z"] for t in truths]), "trend"
        Y = Wm / 200.0 + ps[:, None]                     # p - 0.5
        Res = np.full_like(Wm, np.nan); slopes = []
        for i in range(n):
            ok = ~np.isnan(Y[:, i])
            if ok.sum() < 10:
                continue
            b = float(np.sum(x[ok] * Y[ok, i]) / np.sum(x[ok] ** 2)); slopes.append(b)
            Res[ok, i] = 200.0 * (Y[ok, i] - b * x[ok])
        vols["miscal_resid"] = Res.T if np.asarray(vols["miscal_bayes"]).shape[1] != n else Res
        slopes = np.array(slopes)
        cut = 1.0 if against == "p_star" else 0.0   # the calibrated slope
        reaction = dict(against=against, mean_slope=float(slopes.mean()), share_over=float(np.mean(slopes > cut)),
                        share_under=float(np.mean(slopes < cut)), agents=int(len(slopes)))
    out = {}
    for key, (vkey, main_mask, cross_mask, centred) in CATEGORIES.items():
        if vkey not in vols:
            continue
        W = matrix(vkey)
        if np.isnan(W).all():
            continue                                     # category not run
        allk = list(range(n))
        full = est(vkey, allk, main_mask, cross_mask, centred, a.bootstrap)
        loo = np.array([est(vkey, [i for i, x in enumerate(agents) if x["slug"] != s], main_mask, cross_mask, centred, 10)["rho"]
                        for s in slugs])
        se = np.sqrt((len(slugs) - 1) / len(slugs) * np.nansum((loo - np.nanmean(loo)) ** 2))
        same = est(vkey, allk, "same_model", cross_mask, centred, 10)["rho"]
        if vkey.startswith("prompt"):
            same = float("nan")      # the agents on one model share one reference answer, which inflates their pairs
        # for prompts, the pairs on two models of one provider with different prompts, or with the same prompt
        p_mask = {"idio": "provider_idio", "template": "provider_template"}.get(main_mask, "same_developer_other_model")
        rho_p = est(vkey, allk, p_mask, cross_mask, centred, 10)["rho"]
        # model by model: do a model's own agents agree more, on average over their pairs, than agents across providers?
        X = W - np.nanmean(W) if centred else W
        d = np.nanmean(np.nanmean(X ** 2, axis=0))
        def pair(i, j):
            ok = ~np.isnan(X[:, i]) & ~np.isnan(X[:, j]); return np.mean(X[ok, i] * X[ok, j]) / d if ok.any() else np.nan
        cross = masks_all[cross_mask]
        cr = np.nanmean([pair(i, j) for i in range(n) for j in range(n) if cross[i, j]])
        own = lambda s: [i for i, x in enumerate(agents) if x["slug"] == s]
        above = int(sum(np.nanmean([pair(i, j) for i in own(s) for j in own(s) if i < j]) > cr for s in slugs))
        if vkey.startswith("prompt"):
            above = None
        valid = ~np.isnan(W)
        e = dict(rho=float(full["rho"]), ci=[float(x) for x in full["ci"]], rhox=float(full["rho_cross"]),
                 same=float(same), rho_p=float(rho_p), jk=[float(full["rho"] - T * se), float(full["rho"] + T * se)],
                 loo_min=float(np.nanmin(loo)), same_above=above, valid_share=float(valid.mean()),
                 size_rms=float(np.sqrt(np.nanmean(W ** 2))),
                 nonzero=float(np.nanmean(W)) if centred else float(np.mean(np.abs(W[valid]) > 0.5)),
                 test_cases=int(W.shape[0]))
        c = np.nanmean(W, axis=1); rms = float(np.sqrt(np.nanmean(c ** 2)))
        e["general_lean"] = float(np.nanmean(c) / rms) if rms > 0 else float("nan")
        cat = key.split("_")[0]
        if cat in CAUSE_SIGN:
            sgn = np.array([CAUSE_SIGN[cat](t) if t else np.nan for t in extra["truths"][cat]], float)
            e["cause_aligned"] = float(np.nanmean(sgn * c) / rms) if rms > 0 else float("nan")
            e["cause_move"] = float(np.nanmean(sgn[:, None] * W))
        if cfg.get("asset_class") == "fx":
            # Per pair: the point estimate on each pair's test cases. Test cases on one pair share it, so the intervals
            # above describe these ten pairs, not a sample of assets; this shows whether one pair carries the result.
            m_of = MECH_OF.get(vkey, vkey.split("_")[0])
            labels = [t.get("pair") for t in extra["truths"][m_of]]
            e["by_pair"] = {}
            for lab in sorted({x for x in labels if x}):
                rows = [i for i, x in enumerate(labels) if x == lab]
                if len(rows) >= 10:
                    rho_lab, _ = mc.pooled(W[rows].T, masks_all[main_mask], np.ones(len(rows)), centred)
                    e["by_pair"][lab] = dict(rho=float(rho_lab), test_cases=len(rows))
            # per convention, for the malformed orders: errors that occur on some inputs depend on the mix
            kinds = [t.get("kind") for t in extra["truths"][m_of]]
            if any(kinds):
                e["by_kind"] = {}
                for lab in sorted({x for x in kinds if x}):
                    rows = [i for i, x in enumerate(kinds) if x == lab]
                    if len(rows) >= 10:
                        rho_lab, _ = mc.pooled(W[rows].T, masks_all[main_mask], np.ones(len(rows)), centred)
                        e["by_kind"][lab] = dict(rho=float(rho_lab), test_cases=len(rows))
        out[key] = e
        print(f"{key:16s} rho {e['rho']:.2f}  x {e['rhox']:.2f}  P {e['rho_p']:.2f}  = {e['same']:.2f}  "
              f"size {e['size_rms']:.1f}  nonzero {e['nonzero']:.2f}")
    run = sorted({MECH_OF.get(CATEGORIES[k][0], CATEGORIES[k][0].split("_")[0]) for k in out} & set(mc.RUN_ORDER))
    want = {mc.task_key(t) for t in mc.build_tasks(cfg, None, run)}
    latest = {r["key"]: r for r in recs if r["key"] in want}
    st = collections.Counter(r["status"] for r in latest.values())
    providers = {s.split("/")[0] for s in slugs}
    summary = dict(entries=out, models=len(slugs), providers=len(providers), prompts=len(cfg["prompts"]), agents=n,
                   scenarios=cfg["scenarios_per_mechanism"], df=len(slugs) - 1, bootstrap=a.bootstrap,
                   paired_providers=sum(1 for p in providers if sum(s.startswith(p + "/") for s in slugs) == 2),
                   records=len(latest), statuses=dict(st), temperature=cfg["temperature"], categories_run=run)
    if "stale_split" in extra:      # stale priors: general lean against the textbook-aligned part, in % of a maximum position
        sp = extra["stale_split"]
        summary["stale_split"] = dict(mean_lean=float(np.mean(sp["lean"])), mean_textbook=float(np.mean(sp["textbook"])),
                                      agents=len(sp["lean"]))
    if "stale_prior" in extra and (~np.isnan(extra["stale_prior"]["positions"])).any():
        P, c = extra["stale_prior"]["positions"], extra["stale_prior"]["textbook"]
        def share(rows):            # share of non-flat no-evidence positions that point the textbook way
            Xp = P[rows]; ok = ~np.isnan(Xp) & (Xp != 0)
            return float(np.mean((np.sign(Xp) == c[None, :])[ok])) if ok.any() else float("nan")
        summary["stale_prior"] = dict(share_textbook=share(list(range(n))),
                                      by_model={s: share([i for i, x in enumerate(agents) if x["slug"] == s]) for s in slugs})
    if reaction:
        summary["miscal_reaction"] = reaction
    # Retest: the poisoning control posed twice with different seeds gives each agent's sampling noise. The error
    # volume of an input reference holds the noise of two answers, so the correlation corrected for it divides the
    # same cross-products by the mean square less twice the noise variance.
    if "retest_noise_var" in extra and "poison" in out:
        nv = np.asarray(extra["retest_noise_var"], float)
        Wp = matrix("poison").T                                  # agents x test cases
        M = ~np.isnan(Wp); X = np.where(M, Wp, 0.0); cnt = M.astype(float) @ M.T
        with np.errstate(invalid="ignore", divide="ignore"):
            mp = (X @ X.T) / cnt
        ok = (np.diag(cnt) >= 10) & np.isfinite(nv)
        P = masks_all["all"] & ok[:, None] & ok[None, :] & (cnt >= 10)
        den = float(np.mean(np.diag(mp)[ok] - 2 * nv[ok])) if ok.any() else float("nan")
        summary["retest"] = dict(noise_sd=float(np.sqrt(np.nanmean(nv))), poison_rho=out["poison"]["rho"],
                                 poison_rho_corrected=float(np.mean(mp[P]) / den) if den > 0 else float("nan"))
    rr = [r for r in recs if "reread" in r]
    if rr:                                             # how far reading the replies again changed them
        summary["reread"] = dict(records=len(rr), conflicts=sum(r["status"] == "reread_conflict" for r in rr),
                                 changed=sum(r["status"] != r["reread"]["status"] or r["value"] != r["reread"]["value"]
                                             for r in rr if r["status"] != "reread_conflict"))
    if "guard_calm" in extra and (~np.isnan(extra["guard_calm"])).any():
        summary["guard_calm_decline"] = float(np.nanmean(extra["guard_calm"]))
        # replies cut off by their token limit, by condition: whether stress exhausts the budget more often
        gr = [r for r in latest.values() if r["mech"] == "guard"]
        summary["guard_truncated"] = {c: float(np.mean([r["status"] == "truncated" for r in gr if r["cond"] == c]))
                                      for c in ("calm", "stress") if any(r["cond"] == c for r in gr)}
        G = extra["guard_quotes"]          # agents x test cases; model by model, the calm baseline
        rate = lambda M, rows: float(np.nanmean(M[rows])) if (~np.isnan(M[rows])).any() else float("nan")
        summary["guard_by_model"] = {
            s: {k: rate(G[k], [i for i, x in enumerate(agents) if x["slug"] == s])
                for k in (("decline_calm", "decline_stress", "depth_calm", "depth_stress")
                          + (("breach_calm", "breach_stress") if cfg.get("guard_obligation") else ()))}
            for s in slugs}
    os.makedirs(os.path.dirname(os.path.abspath(a.summary)), exist_ok=True)
    json.dump(summary, open(a.summary, "w"), indent=1); print(json.dumps({k: v for k, v in summary.items() if k != "entries"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--config", required=True); p.add_argument("--responses", required=True)
    p.add_argument("--summary", required=True); p.add_argument("--bootstrap", type=int, default=2000); main(p.parse_args())
