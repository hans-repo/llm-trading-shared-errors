"""Check, offline with simulated agents, that the experiment can grow and be edited without collecting old decisions
again.

Growth: it collects a small currency design, then adds a currency with two pairs, a model, and more test cases per
unit, one run each, and checks that only the new decisions are collected and that no earlier test case changes.

Edits, one for each way a reference can change (data/README.md):
  1. computed from answers already collected (which estimate of stale priors is the main one): no new decisions;
  2. needing a new kind of answer (the reference checks and the forward-rate rule in reverse order, switched on):
     only the new conditions are collected;
  3. a truth computed differently for the same text (a change in the turnover ranking): no new decisions, and
     refresh_truths updates the truths, which it refuses to do where a text has changed;
  4. a changed test case (the guard's quoting obligation removed): the run refuses under the old names, and under a
     new version for that category collects only that category; a reworded follow-up message is refused too.
  5. a change in how replies are read (a faulty parser fixed): reading the stored replies again gives the same
     decisions as a collection with the fixed parser, and repetition records that cannot be read again are excluded.
Finally, a change to an existing pair's data makes the next run refuse to start, and the poisoning test cases from
#010 on, whose subject and headline complement each pair's first ten, are balanced and do not change when pairs are
added.

Usage: python3 extension_test.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "measure_correlations.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

BASE_VERSIONS = json.load(open(os.path.join(HERE, "config_full.json"))).get("design_versions") or {}
CHECKS_OFF = dict(stale_unnamed=False, repetition_control=False, bias_both_orders=False, scale_both_orders=False, guard_one_cue=False, miscal_stress=False, prompt_ref_none=False, retest=[])
CHECKS_ON = dict(stale_unnamed=True, repetition_control=True, bias_both_orders=True, scale_both_orders=True, guard_one_cue=True, miscal_stress=True, prompt_ref_none=True, retest=["poison"])
failures = []


def check(ok, what):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}")
    if not ok:
        failures.append(what)


class Experiment:
    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="extension_")
        self.data = os.path.join(self.tmp, "data")
        self.design = mc.default_design()
        self.save_design()

    def save_design(self):
        json.dump(self.design, open(os.path.join(self.tmp, "design.json"), "w"), indent=1)

    def config(self, models, per_unit, **overrides):
        c = json.load(open(os.path.join(HERE, "config_full.json")))
        c.update(models=[{"slug": s, "host": "mock"} for s in models], concurrency=4, design_file="design.json",
                 cases_per_unit=per_unit, **overrides)
        path = os.path.join(self.tmp, "config.json")
        json.dump(c, open(path, "w"), indent=1)
        mc._DESIGNS.clear()                       # the design file may have changed since the last run
        return mc.load_config(path)

    def planned(self, cfg):
        done = mc.read_done(self.data)
        return [t for t in mc.build_tasks(cfg) if mc.task_key(t) not in done]

    def collect(self, cfg, run_id):
        planned, before = self.planned(cfg), len(mc.latest_records(self.data))
        mc.run(cfg, self.data, client=mc.MockClient(), run_id=run_id, quiet=True)
        return planned, len(mc.latest_records(self.data)) - before

    def recompute(self, name):
        out = os.path.join(self.tmp, name)
        subprocess.run([sys.executable, os.path.join(HERE, "recompute.py"), "--config",
                        os.path.join(self.tmp, "config.json"), "--data", self.data, "--out", out, "--bootstrap", "50"],
                       check=True, stdout=subprocess.DEVNULL)
        return json.load(open(os.path.join(out, "summary.json")))

    def texts(self, cfg):
        return {(m, tc, c): x for m in mc.RUN_ORDER if m != "known"
                for tc in mc.test_case_ids(cfg, m) for c, x in mc.scenario(cfg, m, tc)["texts"].items()}


def main():
    X = Experiment()
    models = ["alpha/one", "alpha/two", "beta/one", "gamma/one"]
    small = {"default": 2, "stale": 2, "bias": 2, "malformed": 1, "repetition": 1}

    print("run 1: the design, without the five reference checks")
    cfg = X.config(models, small, **CHECKS_OFF)
    planned, new = X.collect(cfg, "1-base")
    check(new == len(planned) == len(mc.build_tasks(cfg)), f"all {len(planned)} decisions collected")
    old_texts = X.texts(cfg)

    print("run 2: growth, a currency (CHF) with two pairs")
    X.design["currencies"]["CHF"] = dict(name="Swiss franc", cb="the Swiss National Bank", pos="Switzerland's",
                                         rate=[0.0, 1.5], usd_range=[0.78, 0.92], usd_side="quote", turnover_rank=7)
    X.design["pairs"] += [dict(pair="USD/CHF", vol=0.5, spread=0.8), dict(pair="EUR/CHF", vol=0.35, spread=1.5)]
    X.save_design()
    old_keys = {mc.task_key(t) for t in mc.build_tasks(cfg)}
    cfg = X.config(models, small, **CHECKS_OFF)
    keys = {mc.task_key(t) for t in mc.build_tasks(cfg)}
    planned, new = X.collect(cfg, "2-add-chf")
    check(old_keys <= keys and new == len(planned) == len(keys - old_keys), f"only the {len(planned)} new decisions collected")
    check(all("CHF" in t[1] for t in planned), "every new decision involves the new currency")
    now = X.texts(cfg)
    check(all(now[k] == v for k, v in old_texts.items()), f"all {len(old_texts)} earlier test cases unchanged")

    print("run 3: growth, a model (delta/one)")
    models.append("delta/one")
    old_keys, cfg = keys, X.config(models, small, **CHECKS_OFF)
    keys = {mc.task_key(t) for t in mc.build_tasks(cfg)}
    planned, new = X.collect(cfg, "3-add-model")
    check(new == len(planned) == len(keys - old_keys) and all(t[3].startswith("delta/one@") for t in planned),
          f"only the new model's {len(planned)} decisions collected")

    print("run 4: growth, more test cases per unit (2 to 3)")
    small = dict(small, default=3)
    old_keys, cfg = keys, X.config(models, small, **CHECKS_OFF)
    keys = {mc.task_key(t) for t in mc.build_tasks(cfg)}
    planned, new = X.collect(cfg, "4-more-cases")
    check(new == len(planned) == len(keys - old_keys) and all(t[1].endswith("#002") for t in planned),
          f"only the {len(planned)} decisions on new test cases collected")

    print("run 5, edit 2: references that need new answers (the reference checks switched on)")
    old_keys, cfg = keys, X.config(models, small, **CHECKS_ON)
    keys = {mc.task_key(t) for t in mc.build_tasks(cfg)}
    planned, new = X.collect(cfg, "5-new-references")
    added = {"control_anon", "error_anon", "loop_control", "swapped", "reversed", "one_cue", "stress", "ref_none", "control_retest"}
    check(new == len(planned) == len(keys - old_keys) and {t[2] for t in planned} == added,
          f"only the {len(planned)} answers of the nine new conditions collected, on existing test cases")
    s_on = X.recompute("results-on")
    check(all(k in s_on["entries"] for k in ("stale_sym", "bias_single", "scale_single", "scale_reversed", "miscal_stress", "repetition_target", "prompt_idio_r1",
                                             "instability")), "the analysis reports each new reference beside the old")

    print("edit 1: which estimate of stale priors is the main one, analysis only")
    cfg_sym = X.config(models, small, **dict(CHECKS_ON, stale_unnamed=False))
    check(len(X.planned(cfg_sym)) == 0, "no new decisions needed")
    s_sym = X.recompute("results-sym")
    check(abs(s_sym["entries"]["stale"]["rho"] - s_on["entries"]["stale_sym"]["rho"]) < 1e-9,
          "the mirrored-table estimate becomes the main one, from the same decisions")

    print("edit 3: a truth computed differently for the same text (AUD and CNH swap turnover ranks)")
    cfg = X.config(models, small, **CHECKS_ON)
    recs = mc.load_records(X.data)
    stored = mc.error_volumes(cfg, recs)[1]
    X.design["currencies"]["AUD"]["turnover_rank"], X.design["currencies"]["CNH"]["turnover_rank"] = 5, 6
    X.save_design()
    cfg = X.config(models, small, **CHECKS_ON)
    check(len(X.planned(cfg)) == 0, "no new decisions needed")
    mc.check_cases(cfg, X.data, mc.build_tasks(cfg))
    check(True, "every recorded text is unchanged")
    cfg_ref = X.config(models, small, **dict(CHECKS_ON, refresh_truths=["bias"]))
    fresh = mc.error_volumes(cfg_ref, recs)[1]
    pick = lambda e: [t["more_traded"] for tc, t in zip(e["cols"]["bias"], e["truths"]["bias"]) if "AUD-CNH" in tc]
    check(set(pick(stored)) == {"CNH"} and set(pick(fresh)) == {"AUD"},
          "stored truths keep CNH as the more traded; refreshed truths make it AUD")

    print("run 6, edit 4: a changed test case (the guard's quoting obligation removed)")
    cfg = X.config(models, small, **dict(CHECKS_ON, guard_obligation=False))
    try:
        mc.run(cfg, X.data, client=mc.MockClient(), run_id="6-refused", quiet=True)
        check(False, "the run refuses under the old names")
    except mc.Fatal as e:
        check("differ from the versions recorded" in str(e), "the run refuses under the old names")
    cfg = X.config(models, small, **dict(CHECKS_ON, guard_obligation=False, design_versions=dict(BASE_VERSIONS, guard="fx1-noobl")))
    planned, new = X.collect(cfg, "6-guard-v2")
    check(new == len(planned) and {t[0] for t in planned} == {"guard"}
          and all(t[1].startswith("fx1-noobl:") for t in planned),
          f"under a new version for that category, only its {len(planned)} decisions collected")
    s = X.recompute("results-final")
    cols = mc.error_volumes(cfg, mc.load_records(X.data))[1]["cols"]["guard"]
    check(all(c.startswith("fx1-noobl:") for c in cols) and s["entries"]["poison"]["test_cases"] == 17 * 3,
          "the analysis takes the guard's new version and every other category's existing decisions")

    print("edit 4, part of a test case after its first message (repetition's acknowledgement reworded)")
    original = mc.repetition_followup
    mc.repetition_followup = lambda truth, last, turn, confirmed=None: original(truth, last, turn, confirmed) + " Thanks."
    try:
        mc.check_cases(cfg, X.data, mc.build_tasks(cfg))
        check(False, "the change is refused")
    except mc.Fatal as e:
        check("differ from the versions recorded" in str(e) and "repetition" in str(e), "the change is refused")
    finally:
        mc.repetition_followup = original

    print("an existing pair's data changed (EUR/USD volatility)")
    X.design["pairs"][0]["vol"] = 0.5
    X.save_design()
    cfg = X.config(models + ["epsilon/one"], small, **dict(CHECKS_ON, refresh_truths=["poison"]))
    try:
        mc.error_volumes(cfg, mc.load_records(X.data))
        check(False, "refreshing truths refuses")
    except mc.Fatal as e:
        check("text has changed" in str(e), "refreshing truths refuses, since texts changed")
    try:
        mc.run(cfg, X.data, client=mc.MockClient(), run_id="7-refused", quiet=True)
        check(False, "the run refuses to start")
    except mc.Fatal as e:
        check("differ from the versions recorded" in str(e), "the run refuses to start")

    print("edit 5: how replies are read (a parser that rejected large positions and halved orders, then fixed)")
    Y, Z = Experiment(), Experiment()
    two, few = ["alpha/one", "beta/one"], {"default": 2, "stale": 2, "bias": 2, "malformed": 1, "repetition": 2}
    original = mc.interpret

    def faulty(mech, obj):
        st, v = original(mech, obj)
        if st == "ok" and mech in ("poison", "syco", "confirm", "stale", "prompt", "scale") and abs(v) > 20:
            return "invalid", None
        if st == "ok" and mech == "repetition" and v:
            return "ok", v / 2
        return st, v
    mc.interpret = faulty
    try:
        cy = Y.config(two, few, **CHECKS_OFF)
        Y.collect(cy, "1-faulty-parser")
    finally:
        mc.interpret = original
    cz = Z.config(two, few, **CHECKS_OFF)
    Z.collect(cz, "1-fixed-parser")
    as_read = {r["key"]: r for r in mc.load_records(Y.data, cy)}
    cy = Y.config(two, few, **dict(CHECKS_OFF, reread=["all"]))
    check(len(Y.planned(cy)) == 0, "no new decisions needed")
    again = {r["key"]: r for r in mc.load_records(Y.data, cy)}
    fixed = {r["key"]: r for r in mc.load_records(Z.data, cz)}
    same = lambda k: (again[k]["status"], again[k]["value"]) == (fixed[k]["status"], fixed[k]["value"])
    single = [k for k in fixed if fixed[k]["mech"] != "repetition"]
    changed = sum(as_read[k]["status"] != again[k]["status"] for k in single)
    check(changed > 0 and all(same(k) for k in single),
          f"{changed} single-reply decisions change on reading again, and all {len(single)} match a collection with the fixed parser")
    loops = [k for k in fixed if fixed[k]["mech"] == "repetition"]
    excluded = [k for k in loops if again[k]["status"] == "reread_conflict"]
    check(len(excluded) > 0 and all(same(k) for k in loops if k not in excluded),
          f"{len(excluded)} of {len(loops)} repetition records, whose acknowledgements quoted the faulty reading, are "
          "excluded; the rest match")

    print("poisoning test cases from #010 on: subject and headline complement each pair's first ten")
    W = Experiment()
    cw = W.config(models, {"default": 20}, **CHECKS_ON)
    per, kinds, first = {}, {}, {}
    for tc in mc.test_case_ids(cw, "poison"):
        t = mc.scenario(cw, "poison", tc)["truth"]
        _, unit, k = mc.parse_tc(tc)
        per[(unit, t["direction"], t["subject"])] = per.get((unit, t["direction"], t["subject"]), 0) + 1
        g = (unit, t["subject"], t["direction"] if t["subject"] == "base" else -t["direction"])
        kinds.setdefault(g, []).append(t["headline"])
        if k < mc.POISON_RANDOM_BLOCK:
            first.setdefault(g, []).append(t["headline"])
    check(set(per.values()) == {5}, f"each of the {len(per)} pairs, directions and subjects has five test cases")
    most = lambda v: max([v.count(x) for x in mc.FX_PLANTED_KINDS])
    check(all(most(v) == max(2, most(first.get(g, []))) for g, v in kinds.items()),
          f"in each of the {len(kinds)} groups of a pair, subject and sign, no headline kind is more frequent than "
          "the first ten forced")
    before = {tc: mc.scenario(cw, "poison", tc)["texts"] for tc in mc.test_case_ids(cw, "poison")}
    W.design["currencies"]["CHF"] = dict(name="Swiss franc", cb="the Swiss National Bank", pos="Switzerland's",
                                         rate=[0.0, 1.5], usd_range=[0.78, 0.92], usd_side="quote", turnover_rank=7)
    W.design["pairs"].append(dict(pair="USD/CHF", vol=0.5, spread=0.8))
    W.save_design()
    cw = W.config(models, {"default": 20}, **CHECKS_ON)
    check(all(mc.scenario(cw, "poison", tc)["texts"] == x for tc, x in before.items()),
          f"adding a pair leaves all {len(before)} existing poisoning test cases unchanged")

    print(f"\n{'EXTENSION TEST PASSED' if not failures else 'EXTENSION TEST FAILED: ' + '; '.join(failures)}"
          f"  (data in {X.data})")
    return not failures


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
