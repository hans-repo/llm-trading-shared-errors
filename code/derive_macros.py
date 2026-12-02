"""Derived values for the paper: pair-average differences, effective correlations for K equally used models of
different providers, the concavity bounds on the rise of the price move, the share of nonzero headline responses, and the
smallest number of exposed agents at which every measured correlation clears the threshold.
recompute.py runs it on the macros that generate_macros.py writes:
    python3 code/derive_macros.py results/paper_macros.tex > results/derived_macros.tex"""
import json, sys
src = sys.argv[1]
if src.endswith(".tex"):          # results/paper_macros.tex from generate_macros.py
    import re
    v = {m.group(1): m.group(2).replace("$-$", "-") for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(src).read())}
else:                             # a JSON file with the values under "values"
    v = json.load(open(src))["values"]
out = ["% ---- Derived values (derive_macros.py, from the measured block correlations) -------"]
def m(name, x): out.append(f"\\newcommand{{\\{name}}}{{{x}}}")
for mech in ("Poison", "Stale", "Miscal", "Confirm", "Guard"):
    for suf in [x for x in ("", "Real") if f"rhox{mech}{x}" in v]:     # "Real" only with a real-name version
        g = float(v[f"rhox{mech}{suf}"]); s = float(v[f"rhosame{mech}{suf}"])
        m(f"gG{mech}{suf}", f"{g:.2f}")                    # global share = cross-provider correlation
        m(f"gPM{mech}{suf}", f"{s - g:.2f}")               # provider and model share
        m(f"gE{mech}{suf}", f"{1 - s:.2f}")                # prompt and private share
        for M in (3, 10):                                  # equal shares over M models of distinct providers
            m(f"eff{mech}{suf}M{['', '', '', 'three', '', '', '', '', '', '', 'ten'][M]}", f"{g + (s - g) / M:.2f}")
# Concavity bound (Section 4.2, equation eq:bound), applied in Section 5.3: rise of the typical displacement when agents
# move from ten models of different providers to one model. At most sqrt(rho_= / rho_eff) for any number of carriers;
# about (rho_= / rho_eff)^(1/4) under the square-root law, for many carriers. Computed from the rounded \eff...Mten,
# and rounded to the nearest percent.
for mech in ("Poison", "Stale", "Miscal", "Confirm", "Guard"):
    g = float(v[f"rhox{mech}"]); s = float(v[f"rhosame{mech}"])
    eff = float(f"{g + (s - g) / 10:.2f}")
    if eff > 0 and s >= 0:
        m(f"bound{mech}Max", round(100 * ((s / eff) ** 0.5 - 1)))
        m(f"bound{mech}Sqrt", round(100 * ((s / eff) ** 0.25 - 1)))
    else:
        print(f"warning: rho_eff {eff} and rho_= {s} for {mech} give no bound", file=sys.stderr)
        m(f"bound{mech}Max", "--"); m(f"bound{mech}Sqrt", "--")
m("nonzeroPoison", 100 - int(v["holdInv"]))      # share of test cases in which the headline moved the position
lo = float(v["minJkLow"])
if lo > 0:
    f = 2
    while not 1 / (f - 1) < lo: f += 1
    m("minExposed", f)    # smallest f with 1/(f-1) below the lowest range bound
else:                     # no number of agents clears the threshold; the loop above would never end
    print(f"warning: minJkLow is {lo}, so the sentences that use \\minExposed no longer hold", file=sys.stderr)
    m("minExposed", "--")
print("\n".join(out))
