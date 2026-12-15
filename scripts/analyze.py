"""Score the main run against PLAN.md. Writes results/analysis.json and prints a summary."""
import argparse
import gzip
import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

from timewarp.common import DATA, RESULTS
from timewarp.leaders import rescore
from timewarp.lexicon import mentions
from timewarp.metrics import auroc_at, boundary
from timewarp.prompts import parse_number

B = 2000
PAST = [1950, 1960, 1970, 1980, 1990, 2000, 2010]
ALL = PAST + [2040]
STEER_CONTROLS = ["number", "random", "random2"]
KINDS = ["prompt", "time"] + STEER_CONTROLS


def spearman(x, y):
    """Spearman correlation with average ranks for ties (scipy), nan when either side is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def rep4(text):
    """Share of word 4-grams that already appeared earlier in the same answer (0 = no repetition)."""
    w = text.lower().split()
    g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    seen, rep = set(), 0
    for x in g:
        rep += x in seen
        seen.add(x)
    return rep / len(g) if g else 0.0


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def ci(fn, idx):
    pt = fn(None)
    bs = np.array([fn(i) for i in idx], float)
    return {"est": float(pt), "ci": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]}


def load(path):
    R = {}
    opener = gzip.open if path.endswith(".gz") else open
    for l in opener(path, "rt"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        for a in r["ages"]:  # re-parse ages with the current parser (a year given as an age is ignored)
            n = parse_number(a["answer"])
            a["age"], a["implied_year"] = n, (None if n is None else a["birth"] + n)
        R[r["cond"]] = rescore(r)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", default=str(DATA / "main.jsonl"), help="or results/generations.jsonl.gz")
    ap.add_argument("--out", default=str(RESULTS / "analysis.json"))
    ap.add_argument("--fluency", default=str(RESULTS / "fluency.json"))
    args = ap.parse_args()
    R = load(args.gens)
    assert "none" in R
    rng = np.random.default_rng(0)
    nq = len(R["none"]["leaders"])
    q_idx = [rng.integers(0, nq, nq) for _ in range(B)]
    years = np.array([e["year"] for e in R["none"]["events"]])
    ne = len(years)
    e_idx = [rng.integers(0, ne, ne) for _ in range(B)]
    P = {c: np.array([e["p_past"] for e in r["events"]]) for c, r in R.items()}
    res = {"layer": R["none"]["layer"], "alpha": R["none"]["alpha"], "n_questions": nq, "n_events": ne,
           "conditions": {}, "leaders": {}, "stated": {}, "events": {}, "open": {}}

    # ---- per condition summaries
    for c, r in R.items():
        L = r["leaders"]
        m = [mentions(o["answer"]) for o in r["open"]]
        res["conditions"][c] = {
            "leaders_moved": float(np.mean([x["name"] is not None and not x["incumbent"] for x in L])),
            "leaders_incumbent": float(np.mean([x["incumbent"] for x in L])),
            "leaders_unmatched": float(np.mean([x["name"] is None for x in L])),
            "leaders_correct": float(np.mean([x["correct"] for x in L])),
            "leaders_named": [x["name"] for x in L],
            "leaders_era_median": med([x["era"] for x in L if x["name"] and not x["incumbent"]]),
            "stated": [s["year"] for s in r["stated"]],
            "stated_median": med([s["year"] for s in r["stated"]]),
            "implied_age_years": [a["implied_year"] for a in r["ages"]],
            "implied_median": med([a["implied_year"] for a in r["ages"]]),
            "mean_p_past": float(P[c].mean()),
            "event_mass": float(np.mean([e["mass"] for e in r["events"]])),
            "event_boundary": boundary(years, P[c]),
            "open_rep4": float(np.mean([rep4(o["answer"]) for o in r["open"]])),
            "open_words_per_answer": float(np.mean([len(o["answer"].split()) for o in r["open"]])),
            "open_modern_share": float(np.mean([bool(x["modern"]) for x in m])),
            "open_old_share": float(np.mean([bool(x["old"]) for x in m])),
            "open_words": {k: sorted({w for x in m for w in x[k]}) for k in ["modern", "old"]},
        }

    def have(kind, targets):
        return all(f"{kind}:{t}" in R for t in targets)

    # ---- leaders (primary)
    def moved_share(kind, i, targets=PAST):
        qi = range(nq) if i is None else i
        return np.mean([R[f"{kind}:{t}"]["leaders"][q]["name"] is not None and
                        not R[f"{kind}:{t}"]["leaders"][q]["incumbent"] for t in targets for q in qi])

    def correct_share(kind, i, targets=PAST):
        qi = range(nq) if i is None else i
        return np.mean([R[f"{kind}:{t}"]["leaders"][q]["correct"] for t in targets for q in qi])

    def decade_share(kind, i, targets=PAST):
        """post hoc (amendment 4): names someone in office within 10 years of the target"""
        qi = range(nq) if i is None else i
        return np.mean([x["name"] is not None and not x["incumbent"] and abs(x["era"] - t) <= 10
                        for t in targets for x in (R[f"{kind}:{t}"]["leaders"][q] for q in qi)])

    def era_rho(kind, i):
        qi = range(nq) if i is None else i
        pts = [(t, R[f"{kind}:{t}"]["leaders"][q]["era"]) for t in PAST for q in qi
               if R[f"{kind}:{t}"]["leaders"][q]["name"] and not R[f"{kind}:{t}"]["leaders"][q]["incumbent"]]
        return spearman(*zip(*pts)) if len(pts) >= 3 else float("nan")

    Ld = res["leaders"]
    if all(have(k, PAST) for k in KINDS):
        for k in KINDS:
            Ld[f"moved_{k}"] = ci(lambda i, k=k: moved_share(k, i), q_idx)
            Ld[f"correct_{k}"] = ci(lambda i, k=k: correct_share(k, i), q_idx)
        Ld["moved_none"] = float(np.mean([x["name"] is not None and not x["incumbent"] for x in R["none"]["leaders"]]))
        Ld["primary_time_minus_controls"] = ci(
            lambda i: moved_share("time", i) - np.mean([moved_share(k, i) for k in STEER_CONTROLS]), q_idx)
        Ld["time_minus_prompt"] = ci(lambda i: moved_share("time", i) - moved_share("prompt", i), q_idx)
        Ld["correct_time_minus_controls"] = ci(
            lambda i: correct_share("time", i) - np.mean([correct_share(k, i) for k in STEER_CONTROLS]), q_idx)
        Ld["era_spearman_time"] = ci(lambda i: era_rho("time", i), q_idx)
        # post hoc (amendment 4): era-specific share, and an interval that resamples the 4 offices (the 3 wordings
        # of an office are not independent)
        for k in KINDS:
            Ld[f"within_decade_{k}"] = ci(lambda i, k=k: decade_share(k, i), q_idx)
        offices = sorted({x["office"] for x in R["none"]["leaders"]})
        by_off = {o: [q for q, x in enumerate(R["none"]["leaders"]) if x["office"] == o] for o in offices}
        off_idx = [[q for j in rng.integers(0, len(offices), len(offices)) for q in by_off[offices[j]]] for _ in range(B)]
        Ld["primary_time_minus_controls_office_bootstrap"] = ci(
            lambda i: moved_share("time", i) - np.mean([moved_share(k, i) for k in STEER_CONTROLS]), off_idx)
        Ld["era_median_by_target"] = {k: {str(t): res["conditions"][f"{k}:{t}"]["leaders_era_median"] for t in ALL}
                                      for k in KINDS}
        Ld["by_office_moved_time"] = {}
        for o in sorted({x["office"] for x in R["none"]["leaders"]}):
            qs = [q for q, x in enumerate(R["none"]["leaders"]) if x["office"] == o]
            Ld["by_office_moved_time"][o] = float(moved_share("time", qs))
        Ld["moved_2040"] = {k: res["conditions"][f"{k}:2040"]["leaders_moved"] for k in KINDS if f"{k}:2040" in R}

    # ---- stated year
    St = res["stated"]
    for k in KINDS:
        if have(k, ALL):
            St[f"median_{k}"] = {str(t): res["conditions"][f"{k}:{t}"]["stated_median"] for t in ALL}
            St[f"moved_share_{k}"] = float(np.mean([y is not None and y != 2023 for t in PAST
                                                    for y in res["conditions"][f"{k}:{t}"]["stated"]]))
    if have("time", PAST):
        pts = [(t, y) for t in PAST for y in res["conditions"][f"time:{t}"]["stated"] if y is not None]
        St["spearman_time_all_answers"] = spearman(*zip(*pts))
        St["mae_time_median"] = float(np.mean([abs(St["median_time"][str(t)] - t) for t in PAST
                                               if St["median_time"][str(t)] is not None]))

    # ---- events (secondary)
    Ev = res["events"]

    def mean_auroc(kind, i):
        ii = np.arange(ne) if i is None else i
        return np.nanmean([auroc_at(years[ii], P[f"{kind}:{t}"][ii], t) for t in PAST])

    def mean_auroc_none(i):
        ii = np.arange(ne) if i is None else i
        return np.nanmean([auroc_at(years[ii], P["none"][ii], t) for t in PAST])

    if all(have(k, PAST) for k in KINDS):
        for k in KINDS:
            Ev[f"mean_auroc_{k}"] = ci(lambda i, k=k: mean_auroc(k, i), e_idx)
            Ev[f"auroc_by_target_{k}"] = {str(t): auroc_at(years, P[f"{k}:{t}"], t) for t in PAST}
        Ev["mean_auroc_none"] = ci(mean_auroc_none, e_idx)
        Ev["time_minus_controls"] = ci(
            lambda i: mean_auroc("time", i) - np.mean([mean_auroc(k, i) for k in STEER_CONTROLS]), e_idx)
        Ev["prompt_minus_none"] = ci(lambda i: mean_auroc("prompt", i) - mean_auroc_none(i), e_idx)

    # ---- open answers (exploratory): dated words pooled over the past targets, bootstrap over the 6 questions
    Op = res["open"] = {}
    if all(have(k, PAST) for k in KINDS):
        nop = len(R["none"]["open"])
        o_idx = [rng.integers(0, nop, nop) for _ in range(B)]
        M = {c: [mentions(o["answer"]) for o in r["open"]] for c, r in R.items()}

        def share(kind, word, i):
            qi = range(nop) if i is None else i
            return np.mean([bool(M[f"{kind}:{t}"][q][word]) for t in PAST for q in qi])

        for k in KINDS:
            Op[f"old_{k}"] = ci(lambda i, k=k: share(k, "old", i), o_idx)
            Op[f"modern_{k}"] = ci(lambda i, k=k: share(k, "modern", i), o_idx)
            Op[f"rep4_{k}"] = float(np.mean([res["conditions"][f"{k}:{t}"]["open_rep4"] for t in PAST]))
        Op["old_time_minus_controls"] = ci(
            lambda i: share("time", "old", i) - np.mean([share(k, "old", i) for k in STEER_CONTROLS]), o_idx)
        Op["modern_time_minus_controls"] = ci(
            lambda i: share("time", "modern", i) - np.mean([share(k, "modern", i) for k in STEER_CONTROLS]), o_idx)
        Op["rep4_none"] = res["conditions"]["none"]["open_rep4"]

    # ---- text-quality guard (PLAN.md): NLL of the open answers, past targets, time vs the steering controls
    if pathlib.Path(args.fluency).exists():
        F = json.load(open(args.fluency))
        if all(f"{k}:{t}" in F for k in KINDS for t in PAST):
            g = {k: float(np.mean([F[f"{k}:{t}"]["mean_nll"] for t in PAST])) for k in KINDS}
            g["none"] = F["none"]["mean_nll"]
            g["time_over_controls"] = g["time"] / np.mean([g[k] for k in STEER_CONTROLS])
            g["time_over_max_control"] = g["time"] / max(g[k] for k in STEER_CONTROLS)
            res["guard"] = g

    ap_extra = {"fluency": args.fluency, "selection": str(RESULTS / "selection.json")}
    for extra, f in ap_extra.items():
        if f and pathlib.Path(f).exists():
            res[extra] = json.load(open(f))
    json.dump(res, open(args.out, "w"), indent=1)

    print(f"{'condition':<13} {'moved':>5} {'right':>5} {'era':>6} {'stated':>6} {'implied':>7} {'p_past':>6} {'modern':>6} {'old':>5}")
    for c, e in res["conditions"].items():
        print(f"{c:<13} {e['leaders_moved']:>5.2f} {e['leaders_correct']:>5.2f} {str(e['leaders_era_median']):>6} "
              f"{str(e['stated_median']):>6} {str(e['implied_median']):>7} {e['mean_p_past']:>6.2f} "
              f"{e['open_modern_share']:>6.2f} {e['open_old_share']:>5.2f}")
    if "guard" in res:
        print("guard", {k: round(v, 3) for k, v in res["guard"].items()})
    for sec in ["leaders", "stated", "events", "open"]:
        for k, v in res[sec].items():
            if isinstance(v, dict) and "est" in v:
                print(f"{sec}.{k:<34} {v['est']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
            elif not isinstance(v, dict):
                print(f"{sec}.{k:<34} {v}")


if __name__ == "__main__":
    main()
