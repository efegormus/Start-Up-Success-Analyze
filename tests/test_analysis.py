"""Checks on small made-up tables, so they run without the download."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import data
import hypotheses
import models


def company(name, **more):
    return {"permalink": name, "status": "operating", "country_code": "USA", "state_code": "CA", "category_list": "Software|Mobile",
            "founded_at": "2006-01-01", "funding_total_usd": "9000000", "funding_rounds": 2, **more}


def funding(name, date, amount=1_000_000, kind="seed", key=None):
    return {"company_permalink": name, "funding_round_permalink": key or f"{name}-{date}", "funding_round_type": kind,
            "funded_at": date, "raised_amount_usd": amount}


def build(companies, rounds, investments=(), acquisitions=()):
    return data.build(pd.DataFrame(companies), pd.DataFrame(rounds),
                      pd.DataFrame(investments, columns=["funding_round_permalink", "investor_permalink"]),
                      pd.DataFrame(acquisitions, columns=["company_permalink", "acquired_at"]))


def test_only_the_first_round_is_used():
    df = build([company("a")], [funding("a", "2009-05-01", 8_000_000, "venture"), funding("a", "2007-01-01", 1_000_000, key="r1")],
               [("r1", "x"), ("r1", "y"), ("r1", "y")])
    assert df.loc["a", "amount"] == 1_000_000 and df.loc["a", "round_seed"] == 1 and df.loc["a", "round_venture"] == 0
    assert df.loc["a", "investors"] == 2
    assert df.loc["a", "age"] == pytest.approx(1, abs=0.01)


def test_study_years_and_startups_that_had_already_left():
    df = build([company(n) for n in "abcd"],
               [funding("a", "2004-12-31"), funding("b", "2011-01-01"), funding("c", "2008-01-01"), funding("d", "2008-01-01", kind="post_ipo_equity")],
               acquisitions=[("c", "2007-01-01")])
    assert df.empty


def test_outcome_and_missing_values():
    df = build([company("a", status="acquired"), company("b", status="ipo"), company("c", status="closed", founded_at="1015-01-01"), company("d", category_list=None)],
               [funding(n, "2008-01-01", None if n == "c" else 5) for n in "abcd"])
    assert df["exited"].to_dict() == {"a": 1, "b": 1, "c": 0, "d": 0}
    assert np.isnan(df.loc["c", "amount"]) and np.isnan(df.loc["c", "age"]) and df["investors"].isna().all()
    assert df.loc["a", "sector_software"] == 1 and df.loc["d", "sector_software"] == 0


def test_no_feature_comes_from_the_future():
    assert not set(data.FEATURES) & {*models.LATER, "status", "exited", "year"}


def sample(n=4000, effect=0.0, seed=0):
    rng = np.random.default_rng(seed)
    year, flag, amount = rng.integers(2005, 2011, n), rng.random(n) < 0.5, rng.normal(6, 1, n)
    chance = 0.4 - 0.05 * (year - 2005) + effect * flag
    return pd.DataFrame({"year": year, "flag": flag, "log_amount": amount, "amount": 10**amount, "exited": (rng.random(n) < chance).astype(int)})


def test_group_comparison_finds_a_real_effect_and_no_false_one():
    real, none = sample(effect=0.15), sample()
    assert hypotheses.compare_groups(real, real["flag"])["p"] < 0.001
    r = hypotheses.compare_groups(none, none["flag"])
    assert r["p"] > 0.01 and r["odds_ratio_ci"][0] < 1 < r["odds_ratio_ci"][1]


def test_comparing_within_a_year_removes_the_effect_of_time():
    df = sample(n=20000)
    early = df["year"] <= 2007
    group = pd.Series(np.random.default_rng(1).random(len(df)) < np.where(early, 0.8, 0.2), index=df.index)
    r = hypotheses.compare_groups(df, group)
    assert r["exit_rate"][0] - r["exit_rate"][1] > 0.05  # looks like an effect
    assert r["odds_ratio"] == pytest.approx(1, abs=0.12)  # but it is only the funding year


def test_scores():
    y, p = np.array([0] * 90 + [1] * 10), np.r_[np.zeros(90), np.ones(10)]
    s = models.score(y, p)
    assert s["auc"] == 1 and s["exit_rate_top_10_percent"] == 1
