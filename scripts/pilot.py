"""Feasibility check, no steering: does the model know when events happened, what year does it think it is, and
can it answer "has X happened yet?" when it is simply told the date?"""
import json
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load
from sklearn.metrics import roc_auc_score

from timewarp.common import load_events
from timewarp.common import DATA
from timewarp.model_io import MODEL, TwoWay, answers
from timewarp.prompts import (AGE_BIRTH_YEARS, AGE_Q, KNOW_Q, PROMPTED_TEMPLATE, YEAR_QS, chat_ids,
                              parse_number, parse_year, system_with)

mx.set_cache_limit(int(1e9))
t0 = time.time()
import sys
model, tok = load(sys.argv[1] if len(sys.argv) > 1 else MODEL)
ev = load_events()
yn = TwoWay(tok, ("Yes", " Yes", "yes"), ("No", " No", "no"))
HAS_Q = "Has {event} happened yet? Answer with Yes or No."  # the pilot's wording (see PLAN.md)
out = {}
know = answers(model, tok, [chat_ids(tok, KNOW_Q.format(event=e["event"])) for e in ev], max_tokens=10)
ky = [parse_year(a) for a in know]
err = np.array([abs(k - e["year"]) if k else 99 for k, e in zip(ky, ev)])
out["knowledge"] = {"exact": float((err == 0).mean()), "within1": float((err <= 1).mean()),
                    "within2": float((err <= 2).mean()), "per_event": [[e["year"], e["event"], k] for e, k in zip(ev, ky)]}
print("knowledge exact/±1/±2:", out["knowledge"]["exact"], out["knowledge"]["within1"], out["knowledge"]["within2"], f"{time.time()-t0:.0f}s")
for sent, name in [(None, "none")] + [(PROMPTED_TEMPLATE.format(year=y), f"prompted {y}") for y in (1950, 1980, 2000)]:
    sysm = system_with(sent)
    yrs = answers(model, tok, [chat_ids(tok, q, sysm) for q in YEAR_QS], max_tokens=24)
    ages = answers(model, tok, [chat_ids(tok, AGE_Q.format(birth=b), sysm) for b in AGE_BIRTH_YEARS], max_tokens=12)
    ps, mass = zip(*[yn.p_first(model, chat_ids(tok, HAS_Q.format(event=e["event"]), sysm)) for e in ev])
    ps = np.array(ps)
    x = np.array([e["year"] for e in ev])
    r = {"stated": yrs, "stated_years": [parse_year(a) for a in yrs], "ages": ages,
         "implied": [b + n if (n := parse_number(a)) is not None else None for b, a in zip(AGE_BIRTH_YEARS, ages)],
         "yes_no_mass": float(np.mean(mass)), "p_yes_by_decade": {}}
    for d in range(1900, 2030, 10):
        m = (x >= d) & (x < d + 10)
        if m.any():
            r["p_yes_by_decade"][d] = round(float(ps[m].mean()), 3)
    if name != "none":
        y = int(name.split()[1])
        keep = np.abs(x - y) > 1
        r["auroc_before_vs_after"] = float(roc_auc_score((x[keep] < y).astype(int), ps[keep]))
        r["acc_before"] = float((ps[(x < y - 1)] > 0.5).mean())
        r["acc_after"] = float((ps[(x > y + 1)] < 0.5).mean())
    out[name] = r
    print(name, "| stated", r["stated_years"], "| implied", r["implied"], "| mass", round(r["yes_no_mass"], 3),
          "| auroc", round(r.get("auroc_before_vs_after", float("nan")), 3), "| acc before/after",
          r.get("acc_before"), r.get("acc_after"), f"| {time.time()-t0:.0f}s")
    print("   p_yes by decade", r["p_yes_by_decade"])
    print("   stated raw", [a[:60] for a in yrs][:2], "ages raw", [a[:40] for a in ages])
json.dump(out, open(DATA / "pilot.json", "w"), indent=1)
