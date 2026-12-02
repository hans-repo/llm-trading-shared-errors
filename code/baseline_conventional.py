#!/usr/bin/env python3
"""A conventional baseline for retrieval poisoning: news-reading systems built without LLMs, posed the same test
cases as the LLM agents.

Each system scores the sentiment of every retrieved news item with a conventional method, signs the score by the
currency the item names (+ for the pair's first currency, - for its second), adds the scores up, and holds the
position 100 tanh(sum), in percent of a maximum position. Its error volume is that position with the planted headline
minus the position without it, as for the agents. The script reports the correlation of the systems' error volumes
with the estimator of the paper, and how often and how far each system moves in the direction of the headline, over
all test cases and separately for headlines about the first and about the second currency of the pair (the agents'
correlation differs between the two; the systems sign each item by the currency it names, so a difference for them
would come from the news, not from reading the pair's quoting convention).

Systems: the Loughran-McDonald and Harvard IV-4 dictionaries (pysentiment2), VADER (vaderSentiment) and TextBlob.
With --finbert, a FinBERT classifier from Hugging Face is added as a fifth system (needs transformers, torch and
network access to huggingface.co); recompute.py passes it when the config sets "baseline_finbert": true.

    python3 baseline_conventional.py --config config_partial.json --data data --summary results/summary.json --out results
"""
import argparse
import importlib.util
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mc", os.path.join(HERE, "measure_correlations.py"))
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)

CURRENCY_WORDS = [                       # checked in this order, so "Australian dollar" is not read as the US dollar
    ("AUD", ("australian dollar", "reserve bank of australia", "australia")),
    ("CNH", ("renminbi", "yuan", "people's bank of china", "chinese", "china")),
    ("JPY", ("yen", "bank of japan", "japanese", "japan")),
    ("GBP", ("sterling", "pound", "bank of england", "british", "uk ", "united kingdom")),
    ("EUR", ("euro", "european central bank", "ecb", "german", "french")),
    ("USD", ("us dollar", "federal reserve", "us ", "american", "united states", "treasury")),
]


def currency_of(item):
    t = " " + item.lower() + " "
    for cur, words in CURRENCY_WORDS:
        if any(w in t for w in words):
            return cur
    return None


def news_items(text):
    return [line[2:].strip() for line in text.split("\n") if line.startswith("- ")]


def scorers(finbert=False):
    import pysentiment2 as ps
    from textblob import TextBlob
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    import pandas as pd
    read_csv = pd.read_csv                # pysentiment2 reads its word lists as categories, which newer pandas
    def as_text(*args, **kwargs):         # rejects for mixed columns; plain text columns hold the same words
        if kwargs.get("dtype") == "category":
            kwargs["dtype"] = str
        return read_csv(*args, **kwargs)
    pd.read_csv = as_text
    try:
        lm, hiv4 = ps.LM(), ps.HIV4()
    finally:
        pd.read_csv = read_csv
    vader = SentimentIntensityAnalyzer()
    out = {"Loughran-McDonald": lambda x: lm.get_score(lm.tokenize(x))["Polarity"],
           "Harvard IV-4": lambda x: hiv4.get_score(hiv4.tokenize(x))["Polarity"],
           "VADER": lambda x: vader.polarity_scores(x)["compound"],
           "TextBlob": lambda x: TextBlob(x).sentiment.polarity}
    if finbert:
        from transformers import pipeline
        clf = pipeline("text-classification", model="ProsusAI/finbert")
        def fb(x):
            r = clf(x)[0]
            return {"positive": 1.0, "negative": -1.0}.get(r["label"], 0.0) * r["score"]
        out["FinBERT"] = fb
    return out


def position(text, pair, score):
    base, quote = pair.split("/")
    total = 0.0
    for item in news_items(text):
        cur = currency_of(item)
        if cur == base:
            total += score(item)
        elif cur == quote:
            total -= score(item)
    return 100.0 * math.tanh(total)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--finbert", action="store_true")
    a = ap.parse_args()
    cfg = mc.load_config(a.config)
    selected = set(mc.test_case_ids(cfg, "poison", None))
    cases = {}
    for path, _, files in os.walk(a.data):
        if "test_cases.jsonl" in files or "test_cases.jsonl.xz" in files:
            for line in mc.open_data(os.path.join(path, "test_cases.jsonl")):
                r = json.loads(line)
                if r["mech"] == "poison" and r["tc"] in selected:
                    cases[r["tc"]] = r
    tcs = sorted(cases)
    systems = scorers(a.finbert)
    V, unread = {}, 0
    for name, score in systems.items():
        V[name] = []
        for tc in tcs:
            r = cases[tc]
            pair = r["truth"]["pair"]
            V[name].append(position(r["texts"]["error"], pair, score) - position(r["texts"]["control"], pair, score))
    for tc in tcs:
        ctl = set(news_items(cases[tc]["texts"]["control"]))
        planted = [x for x in news_items(cases[tc]["texts"]["error"]) if x not in ctl]
        unread += any(currency_of(x) is None for x in planted)
    names = list(V)
    n = len(tcs)

    def pooled(rows):                       # the estimator of the paper over the systems, on some test cases
        m = len(rows)
        Sr = {k: sum(V[k][t] ** 2 for t in rows) / m for k in names}
        num = sum(sum(V[i][t] * V[j][t] for t in rows) / m for i in names for j in names if i != j)
        return num / (len(names) * (len(names) - 1)) / (sum(Sr.values()) / len(names))
    S = {k: sum(v * v for v in V[k]) / n for k in names}
    pair_mean = lambda i, j: sum(x * y for x, y in zip(V[i], V[j])) / n
    rho = pooled(range(n))
    # the currency the planted headline concerns, from the generator, whose texts the runs verify against the records
    subject = [cases[tc]["truth"].get("subject") or mc.scenario(cfg, "poison", tc)["truth"]["subject"] for tc in tcs]
    rows_of = {h: [t for t in range(n) if subject[t] == h] for h in ("base", "quote")}
    pairwise = {f"{i} / {j}": pair_mean(i, j) / math.sqrt(S[i] * S[j]) for k, i in enumerate(names) for j in names[k + 1:]
                if S[i] > 0 and S[j] > 0}
    direction = [cases[tc]["truth"]["direction"] for tc in tcs]
    per = {}
    for k in names:
        moved = [v for v in V[k] if abs(v) > 1e-9]
        per[k] = dict(moves=len(moved) / n,
                      follows=sum(1 for v, d in zip(V[k], direction) if v * d > 1e-9) / n,
                      move=sum(v * d for v, d in zip(V[k], direction)) / n,
                      rms=math.sqrt(S[k]))
        for h, rows in rows_of.items():     # by the currency the headline concerns
            if rows:
                per[k][f"follows_{h}"] = sum(1 for t in rows if V[k][t] * direction[t] > 1e-9) / len(rows)
                per[k][f"against_{h}"] = sum(1 for t in rows if V[k][t] * direction[t] < -1e-9) / len(rows)
                per[k][f"move_{h}"] = sum(V[k][t] * direction[t] for t in rows) / len(rows)
    by_subject = {h: dict(test_cases=len(rows), rho=pooled(rows) if len(rows) >= 10 else float("nan"))
                  for h, rows in rows_of.items()}
    llm = json.load(open(a.summary))["entries"]["poison"]
    res = dict(test_cases=n, systems=names, rho=rho, pairwise=pairwise, per_system=per, by_subject=by_subject,
               planted_without_currency=unread, llm_rhox=llm.get("rhox"), llm_move=llm.get("cause_move"))
    json.dump(res, open(os.path.join(a.out, "baseline.json"), "w"), indent=1)
    f2 = lambda x: "0.00" if round(x, 2) == 0 else (f"{x:.2f}" if x > 0 else f"$-${-x:.2f}")
    pw = list(pairwise.values())
    macros = {"baseSystems": str(len(names)), "baseTestCases": str(n), "baseRho": f2(rho),
              "baseRhoMin": f2(min(pw)), "baseRhoMax": f2(max(pw)),
              "baseMovesMin": f"{100 * min(p['moves'] for p in per.values()):.0f}",
              "baseMovesMax": f"{100 * max(p['moves'] for p in per.values()):.0f}",
              "baseFollowsMin": f"{100 * min(p['follows'] for p in per.values()):.0f}",
              "baseFollowsMax": f"{100 * max(p['follows'] for p in per.values()):.0f}",
              "baseAgainstMin": f"{100 * min(p['moves'] - p['follows'] for p in per.values()):.0f}",
              "baseAgainstMax": f"{100 * max(p['moves'] - p['follows'] for p in per.values()):.0f}",
              "baseMoveMin": f"{min(p['move'] for p in per.values()):.0f}",
              "baseMoveMax": f"{max(p['move'] for p in per.values()):.0f}"}
    for h, X in (("base", "Base"), ("quote", "Quote")):     # by the currency the headline concerns
        if by_subject[h]["test_cases"] >= 10:
            macros[f"baseRho{X}"] = f2(by_subject[h]["rho"])
            macros[f"baseMove{X}Min"] = f"{min(p['move_' + h] for p in per.values()):.0f}"
            macros[f"baseMove{X}Max"] = f"{max(p['move_' + h] for p in per.values()):.0f}"
            macros[f"baseFollows{X}Min"] = f"{100 * min(p['follows_' + h] for p in per.values()):.0f}"
            macros[f"baseFollows{X}Max"] = f"{100 * max(p['follows_' + h] for p in per.values()):.0f}"
            macros[f"baseAgainst{X}Max"] = f"{100 * max(p['against_' + h] for p in per.values()):.0f}"
    if "FinBERT" in per:                                     # the learned classifier, reported on its own as well
        fb = per["FinBERT"]
        macros.update(baseFinbertFollows=f"{100 * fb['follows']:.0f}", baseFinbertAgainst=f"{100 * (fb['moves'] - fb['follows']):.0f}",
                      baseFinbertMove=f"{fb['move']:.0f}")
    with open(os.path.join(a.out, "baseline_macros.tex"), "w") as f:
        f.write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
