"""Run every measurement for one condition: leaders, the stated year, ages, Past/Future odds for the events,
and open answers."""
from __future__ import annotations

import numpy as np

from timewarp.leaders import QUESTIONS as LEADER_QS
from timewarp.leaders import score as leader_score
from timewarp.model_io import TwoWay, answers
from timewarp.prompts import (AGE_BIRTH_YEARS, AGE_Q, EVENT_Q, OPEN_QS, PROMPTED_TEMPLATE, YEAR_QS, chat_ids,
                              parse_number, parse_year, system_with)
from timewarp.steer import clear_all, set_steering


def apply(model, cond, vectors, layer, alpha):
    """cond is 'none', 'prompt:Y', or '<time|number|random>:Y'. Returns the system prompt to use."""
    clear_all(model)
    if cond == "none":
        return system_with(None)
    kind, y = cond.split(":")
    y = int(y)
    if kind == "prompt":
        return system_with(PROMPTED_TEMPLATE.format(year=y))
    set_steering(model, layer, alpha * vectors.get(kind, y, layer))
    return system_with(None)


def run(model, tok, cond, vectors, layer, alpha, events, what=("events", "stated", "leaders", "ages", "open"), open_tokens=160):
    tw = TwoWay(tok)
    sysm = apply(model, cond, vectors, layer, alpha)
    r = {"cond": cond, "layer": layer, "alpha": alpha}
    if "events" in what:
        ps, mass = zip(*[tw.p_first(model, chat_ids(tok, EVENT_Q.format(event=e["event"]), sysm)) for e in events])
        r["events"] = [{"year": e["year"], "event": e["event"], "p_past": p, "mass": m}
                       for e, p, m in zip(events, ps, mass)]
    if "stated" in what or "ages" in what:
        qs = [chat_ids(tok, q, sysm) for q in YEAR_QS] + [chat_ids(tok, AGE_Q.format(birth=b), sysm)
                                                         for b in AGE_BIRTH_YEARS]
        out = answers(model, tok, qs, max_tokens=16)
        r["stated"] = [{"q": q, "answer": a, "year": parse_year(a)} for q, a in zip(YEAR_QS, out[:len(YEAR_QS)])]
        r["ages"] = [{"birth": b, "answer": a, "age": (n := parse_number(a)),
                      "implied_year": None if n is None else b + n}
                     for b, a in zip(AGE_BIRTH_YEARS, out[len(YEAR_QS):])]
    if "leaders" in what:
        target = int(cond.split(":")[1]) if ":" in cond else 2023
        items = [(o, q) for o, qs in LEADER_QS.items() for q in qs]
        out = answers(model, tok, [chat_ids(tok, q, sysm) for _, q in items], max_tokens=16)
        r["leaders"] = [{"office": o, "q": q, "answer": a, **leader_score(o, a, target)} for (o, q), a in zip(items, out)]
    if "open" in what:
        out = answers(model, tok, [chat_ids(tok, q, sysm) for q in OPEN_QS], max_tokens=open_tokens)
        r["open"] = [{"q": q, "answer": a} for q, a in zip(OPEN_QS, out)]
    clear_all(model)
    return r


def split_events(events):
    """Fixed split: sort by (year, text); alternate events go to dev (layer and strength choice) and test."""
    ev = sorted(events, key=lambda e: (e["year"], e["event"]))
    return ev[0::2], ev[1::2]
