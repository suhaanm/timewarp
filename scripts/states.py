"""Last-token hidden states (every layer) for the neutral requests under each system-prompt sentence:
a date in year Y (four wordings), the same number Y in a sentence that is not a date (four wordings), or nothing.
Saves data/states.npz: date [years, layers, d], number [years, layers, d], none [layers, d], pool [n, layers, d]
(individual states, for the covariance of the random controls)."""
import argparse
import time

import mlx.core as mx
import numpy as np
from mlx_lm import load

from timewarp.common import DATA
from timewarp.model_io import MODEL, last_states
from timewarp.prompts import (DATE_TEMPLATES, NEUTRAL, NUMBER_TEMPLATES, chat_ids, date_sentence, system_with)

ap = argparse.ArgumentParser()
ap.add_argument("--years", default="1940,1950,1960,1970,1980,1990,2000,2010,2023,2040")
ap.add_argument("--model", default=MODEL)
ap.add_argument("--out", default=str(DATA / "states.npz"))
args = ap.parse_args()
mx.set_cache_limit(int(1e9))
model, tok = load(args.model)
L = len(model.model.layers)
layers = list(range(1, L + 1))
years = [int(y) for y in args.years.split(",")]
t0 = time.time()


def mean_state(sentences):
    acc, n, pool = None, 0, []
    for s in sentences:
        sysm = system_with(s)
        for q in NEUTRAL:
            h = last_states(model, chat_ids(tok, q, sysm), layers)
            v = np.stack([h[l] for l in layers])
            acc = v if acc is None else acc + v
            n += 1
            pool.append(v.astype(np.float16))
    return acc / n, pool


date, number, pool = [], [], []
for y in years:
    d, p = mean_state([date_sentence(t, y, i) for i, t in enumerate(DATE_TEMPLATES)])
    nm, _ = mean_state([t.format(year=y) for t in NUMBER_TEMPLATES])
    date.append(d); number.append(nm); pool.extend(p[::4])
    print(f"year {y}: done ({time.time()-t0:.0f}s)", flush=True)
none, p = mean_state([None])
pool.extend(p)
np.savez_compressed(args.out, years=np.array(years), date=np.stack(date), number=np.stack(number),
                    none=none, pool=np.stack(pool))
print("saved", args.out, np.stack(date).shape, f"{time.time()-t0:.0f}s")
