"""Sanity checks for spending curve computation."""

import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
from curves import spending_curve, get_ground_truth

PYTHON = "/opt/homebrew/Caskroom/miniforge/base/envs/AuctionNet/bin/python"


def make_toy_df(n=1000, seed=42):
    rng = np.random.default_rng(seed)
    market_prices = rng.uniform(0.05, 1.0, n)
    pvalues = rng.uniform(0.001, 0.05, n)
    lambda_prod = 20.0
    bids = lambda_prod * pvalues
    return pd.DataFrame({
        "market_price": market_prices,
        "pvalue": pvalues,
        "bid": bids,
        "period": 7,
        "advertiser": 0,
        "timestep": 0,
    })


def test_monotone_second():
    df = make_toy_df()
    lambdas, spends, _ = get_ground_truth(df, n_grid=100, auction="second")
    assert np.all(np.diff(spends) >= -1e-9), "Second-price curve must be non-decreasing"
    print("PASS: second-price monotone")


def test_monotone_first():
    df = make_toy_df()
    lambdas, spends, _ = get_ground_truth(df, n_grid=100, auction="first")
    assert np.all(np.diff(spends) >= -1e-9), "First-price curve must be non-decreasing"
    print("PASS: first-price monotone")


def test_zero_at_zero():
    df = make_toy_df()
    mp = df["market_price"].values
    pv = df["pvalue"].values
    s = spending_curve(mp, pv, np.array([0.0]), "second")
    assert s[0] == 0.0, "S(0) must be 0"
    print("PASS: S(0) = 0")


def test_saturation_second():
    """At very high lambda, second-price spend saturates (pays all market prices)."""
    df = make_toy_df()
    mp = df["market_price"].values
    pv = df["pvalue"].values
    s_high = spending_curve(mp, pv, np.array([1e9]), "second")[0]
    assert abs(s_high - mp.sum()) < 1e-6, "S(inf) must equal sum of all market prices"
    print(f"PASS: second-price saturates at {mp.sum():.2f}")


def test_shapes_match():
    df = make_toy_df()
    mp, pv = df["market_price"].values, df["pvalue"].values
    lambdas = np.linspace(0, 50, 50)
    s2 = spending_curve(mp, pv, lambdas, "second")
    s1 = spending_curve(mp, pv, lambdas, "first")
    assert s2.shape == (50,)
    assert s1.shape == (50,)
    print("PASS: output shapes correct")


if __name__ == "__main__":
    test_zero_at_zero()
    test_monotone_second()
    test_monotone_first()
    test_saturation_second()
    test_shapes_match()
    print("\nAll tests passed.")
