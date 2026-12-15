"""How alike are the year directions? Length of each, cosine with the mean of all of them, and with each other,
at the steering layer of a run, over the eight target years. Writes <results>/geometry.json."""
import json

import numpy as np

from timewarp.common import RESULTS
from timewarp.vectors import Vectors

YEARS = [1950, 1960, 1970, 1980, 1990, 2000, 2010, 2040]
V = Vectors()
layer = json.load(open(RESULTS / "selection.json"))["chosen"]["layer"]
T = {y: V.time(y, layer) for y in YEARS}
mean = np.mean([T[y] for y in YEARS], axis=0)
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
out = {"layer": layer, "norm": {y: float(np.linalg.norm(T[y])) for y in YEARS},
       "cos_with_mean": {y: cos(T[y], mean) for y in YEARS},
       # the same, with each year left out of the average it is compared with
       "cos_with_mean_of_others": {y: cos(T[y], np.mean([T[z] for z in YEARS if z != y], axis=0)) for y in YEARS},
       "cos_1950_2010": cos(T[1950], T[2010]), "cos_1950_2040": cos(T[1950], T[2040]),
       "cos_time_number": {y: cos(T[y], V.get("number", y, layer)) for y in YEARS},
       "typical_state_norm": float(np.linalg.norm(V.pool[:, layer - 1].astype(np.float32), axis=1).mean())}
json.dump(out, open(RESULTS / "geometry.json", "w"), indent=1)
print(json.dumps(out, indent=1))
