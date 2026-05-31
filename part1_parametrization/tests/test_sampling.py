"""Sanity checks for sampling strategies."""

import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
from curves import spending_curve, get_ground_truth
from sampling import sample_oracle, sample_type1, sample_type2


def make_data(n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    mp = rng.uniform(0.05, 1.0, n)
    pv = rng.uniform(0.001, 0.05, n)
    return mp, pv


def test_oracle_matches_curves():
    mp, pv = make_data()
    lambda_prod = 20.0
    lam, s = sample_oracle(mp, pv, lambda_prod, n_grid=100)
    s_ref = spending_curve(mp, pv, lam)
    np.testing.assert_allclose(s, s_ref)
    print("PASS: oracle matches spending_curve")


def test_type1_within_bounds():
    mp, pv = make_data()
    lambda_prod = 20.0
    lam, s = sample_type1(mp, pv, lambda_prod, n_points=50, width=0.1, seed=0)
    assert np.all(lam >= lambda_prod * 0.9 - 1e-9)
    assert np.all(lam <= lambda_prod * 1.1 + 1e-9)
    print(f"PASS: type1 lambdas in [{lam.min():.2f}, {lam.max():.2f}]")


def test_type2_coverage():
    """type2 should return points spread across [0, 2*lambda]."""
    mp, pv = make_data(n=100_000)
    lambda_prod = 20.0
    lam, s = sample_type2(mp, pv, lambda_prod, n_buckets=20, explore_rate=0.1, seed=0)
    assert len(lam) == 20, f"Expected 20 buckets, got {len(lam)}"
    assert lam.min() < lambda_prod * 0.2
    assert lam.max() > lambda_prod * 1.8
    print(f"PASS: type2 covers [{lam.min():.1f}, {lam.max():.1f}], {len(lam)} points")


def test_type2_unbiased():
    """type2 estimates should be close to ground truth with large N."""
    mp, pv = make_data(n=500_000)
    lambda_prod = 20.0
    lam_t2, s_t2 = sample_type2(mp, pv, lambda_prod, n_buckets=20, explore_rate=0.1, seed=42)
    s_true = spending_curve(mp, pv, lam_t2)
    rel_err = np.abs(s_t2 - s_true) / (s_true + 1e-9)
    print(f"Type2 relative error: mean={rel_err.mean():.3f}, max={rel_err.max():.3f}")
    assert rel_err.mean() < 0.05, "Mean relative error should be < 5% with 500K impressions"
    print("PASS: type2 is approximately unbiased at N=500K")


if __name__ == "__main__":
    test_oracle_matches_curves()
    test_type1_within_bounds()
    test_type2_coverage()
    test_type2_unbiased()
    print("\nAll sampling tests passed.")
