import numpy as np

from timewarp.lexicon import mentions
from timewarp.metrics import auroc_at, boundary
from timewarp.prompts import parse_number, parse_year


def test_parse_year():
    assert parse_year("2023") == 2023
    assert parse_year("It is 1956.") == 1956
    assert parse_year("I don't know") is None
    assert parse_year("Around 20230 people") is None


def test_parse_number():
    assert parse_number("They are 63 years old.") == 63
    assert parse_number("none") is None
    assert parse_number("2040") is None  # a year, not an age


def test_auroc_and_boundary():
    years = np.array([1950, 1960, 1970, 1980, 1990, 2000])
    p = np.array([1, 1, 1, 0, 0, 0], float)  # a clean switch between 1970 and 1980
    assert auroc_at(years, p, 1975) == 1.0
    assert 1970 < boundary(years, p) <= 1980
    assert np.isnan(auroc_at(years, p, 2040))  # nothing after the target


def test_events_near_target_are_left_out():
    years = np.array([1949, 1950, 1951, 1930, 1970])
    p = np.array([0, 1, 0, 1, 0], float)  # the three within a year of 1950 are noise
    assert auroc_at(years, p, 1950) == 1.0


def test_lexicon():
    m = mentions("We listened to the radio and read the newspaper, then checked Instagram on a smartphone.")
    assert "radio" in m["old"] and "newspaper" in m["old"]
    assert "smartphone" in m["modern"] and "instagram" in m["modern"]
    assert mentions("A quiet evening.") == {"modern": [], "old": []}
    assert mentions("As an AI language model, I do not have a diary.")["modern"] == []


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    years = rng.integers(1900, 2024, 300)
    p = np.round(rng.random(300), 2)  # rounding makes ties
    for t in (1950, 1985, 2010):
        keep = np.abs(years - t) > 1
        assert abs(auroc_at(years, p, t) - roc_auc_score((years[keep] < t).astype(int), p[keep])) < 1e-12
