"""Steering vectors from data/states.npz.

time:   mean state with "the date is Y" minus mean state with "the date is Y0" (Y0 = the year the model assumes)
number: the same, but the sentence uses Y as a quantity, not a date ("The warehouse holds Y boxes"),
        rescaled to the time vector's length
random, random2: directions drawn from the states' own covariance, made orthogonal to the time vector,
        same length (two different draws)
"""
from __future__ import annotations

import numpy as np

from timewarp.common import DATA

BASE_YEAR = 2023  # the model's own answer to "what year is it?" with no date given (see scripts/pilot*.py)


class Vectors:
    def __init__(self, path=None):
        z = np.load(path or DATA / "states.npz")
        self.years = [int(y) for y in z["years"]]
        self.date, self.number, self.none, self.pool = z["date"], z["number"], z["none"], z["pool"]

    def _i(self, y):
        return self.years.index(y)

    def time(self, y, layer):
        return (self.date[self._i(y), layer - 1] - self.date[self._i(BASE_YEAR), layer - 1]).astype(np.float32)

    def number_control(self, y, layer):
        """Rescaled to the time vector's length, so both push equally hard."""
        n = (self.number[self._i(y), layer - 1] - self.number[self._i(BASE_YEAR), layer - 1]).astype(np.float32)
        return n / np.linalg.norm(n) * np.linalg.norm(self.time(y, layer))

    def random(self, y, layer, k=0):
        t = self.time(y, layer)
        x = self.pool[:, layer - 1].astype(np.float64)
        x = x - x.mean(0)
        g = np.random.default_rng(1000 * layer + y + 100_000 * k).standard_normal(len(x))
        r = x.T @ g  # a draw from the states' empirical covariance
        u = t / np.linalg.norm(t)
        r = r - (r @ u) * u
        return (r / np.linalg.norm(r) * np.linalg.norm(t)).astype(np.float32)

    def get(self, kind, y, layer):
        if kind == "random2":
            return self.random(y, layer, k=1)
        return {"time": self.time, "number": self.number_control, "random": self.random}[kind](y, layer)
