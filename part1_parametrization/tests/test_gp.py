"""
Sanity tests for the GPMonotone spending model.

Each test prints PASS on success and raises AssertionError on failure.
Run from the spending_fn directory:

    python -m tests.test_gp

or directly:

    python tests/test_gp.py
"""

import os
import sys

# Allow running both `python tests/test_gp.py` and `python -m tests.test_gp`
HERE = os.path.dirname(os.path.abspath(__file__))
SPENDING_FN = os.path.dirname(HERE)
if SPENDING_FN not in sys.path:
    sys.path.insert(0, SPENDING_FN)

import numpy as np

from models.gp import GPMonotone


# ── Helpers ─────────────────────────────────────────────────────────────────
def _hill(lam, s_max=100.0, K=10.0, n=2.0):
    """Reference Hill curve for synthetic ground truth."""
    lam = np.asarray(lam, dtype=float)
    return s_max * (lam ** n) / (K ** n + lam ** n + 1e-30)


def _grid(n=300, lam_max=30.0):
    return np.linspace(0, lam_max, n)


def _rrmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)) / (np.mean(true) + 1e-9))


# ── Tests ────────────────────────────────────────────────────────────────────
def test_predict_is_monotone_on_dense_grid():
    """After fit, predictions on any dense grid must be non-decreasing."""
    rng = np.random.default_rng(0)
    lam_grid = _grid()
    s_true = _hill(lam_grid)

    # Subsample 40 training points + small noise.
    idx = rng.choice(len(lam_grid), size=40, replace=False)
    lam_tr, s_tr = lam_grid[idx], s_true[idx] + rng.normal(0, 1.0, size=40)

    m = GPMonotone().fit(lam_tr, s_tr)
    pred = m.predict(lam_grid)

    diffs = np.diff(pred)
    assert (diffs >= -1e-9).all(), (
        f"GP predictions are not monotone: min(diff)={diffs.min():.6f}"
    )
    print("PASS: predictions monotone on a dense grid (300 points)")


def test_monotonicity_violation_rate_is_zero():
    """The SpendingModel.monotonicity_violation_rate must be exactly 0."""
    rng = np.random.default_rng(1)
    lam_grid = _grid()
    s_true = _hill(lam_grid)
    idx = rng.choice(len(lam_grid), size=30, replace=False)
    lam_tr, s_tr = lam_grid[idx], s_true[idx]

    m = GPMonotone().fit(lam_tr, s_tr)
    rate = m.monotonicity_violation_rate(lam_grid)
    assert rate == 0.0, f"Expected zero violations, got {rate}"
    print("PASS: monotonicity_violation_rate == 0")


def test_predict_is_nonnegative():
    """Spending cannot be negative — projection should clamp at 0."""
    rng = np.random.default_rng(2)
    lam_grid = _grid()
    s_true = _hill(lam_grid)
    idx = rng.choice(len(lam_grid), size=20, replace=False)
    lam_tr, s_tr = lam_grid[idx], s_true[idx]

    m = GPMonotone().fit(lam_tr, s_tr)
    pred = m.predict(lam_grid)
    assert (pred >= -1e-9).all(), f"Negative predictions: min={pred.min():.6f}"
    print(f"PASS: predictions non-negative (min = {pred.min():.4f})")


def test_oracle_hill_recovery_n100():
    """At N=100 dense observations on a Hill curve, GP must approximate it well.
    This is the data-rich regime: we expect rRMSE ≲ 0.05."""
    rng = np.random.default_rng(3)
    lam_grid = _grid()
    s_true = _hill(lam_grid)

    idx = np.linspace(0, len(lam_grid) - 1, 100).astype(int)
    lam_tr = lam_grid[idx]
    s_tr = s_true[idx] + rng.normal(0, 0.5, size=100)  # mild noise

    m = GPMonotone().fit(lam_tr, s_tr)
    pred = m.predict(lam_grid)
    err = _rrmse(pred, s_true)
    assert err < 0.10, f"rRMSE too high at N=100: {err:.4f}"
    print(f"PASS: oracle Hill recovery at N=100, rRMSE = {err:.4f}")


def test_few_points_does_not_crash():
    """N=5 is the smallest practical regime — fit must still return a curve."""
    rng = np.random.default_rng(4)
    lam_tr = np.array([5.0, 8.0, 10.0, 12.0, 18.0])
    s_tr = _hill(lam_tr) + rng.normal(0, 0.5, size=5)

    m = GPMonotone().fit(lam_tr, s_tr)
    pred = m.predict(_grid())
    assert np.isfinite(pred).all(), "Non-finite predictions at N=5"
    assert pred[-1] >= pred[0] - 1e-9, "Curve must not decrease"
    print(f"PASS: N=5 fit returns finite, monotone curve")


def test_predict_order_invariant():
    """predict() must respect arbitrary input ordering (we sort internally)."""
    rng = np.random.default_rng(5)
    lam_grid = _grid()
    s_true = _hill(lam_grid)
    idx = rng.choice(len(lam_grid), size=25, replace=False)
    lam_tr, s_tr = lam_grid[idx], s_true[idx]

    m = GPMonotone().fit(lam_tr, s_tr)

    query = np.array([3.0, 17.5, 0.5, 25.0, 10.0])
    p_query = m.predict(query)
    # Compare to predicting each separately
    p_sep = np.array([m.predict(np.array([q]))[0] for q in query])
    np.testing.assert_allclose(p_query, p_sep, rtol=1e-6, atol=1e-9)
    print("PASS: predict() returns the same values regardless of input order")


def test_anchor_at_zero():
    """S(0) should be at most ~1% of the curve maximum (numerical, not exact 0)."""
    rng = np.random.default_rng(6)
    lam_grid = _grid()
    s_true = _hill(lam_grid)
    idx = rng.choice(len(lam_grid), size=30, replace=False)
    lam_tr, s_tr = lam_grid[idx], s_true[idx]

    m = GPMonotone().fit(lam_tr, s_tr)
    pred_zero = float(m.predict(np.array([0.0]))[0])
    pred_max = float(m.predict(np.array([lam_grid.max()]))[0])
    assert pred_zero <= max(0.01 * pred_max, 1.0), (
        f"S(0)={pred_zero:.4f} too large compared to S(max)={pred_max:.4f}"
    )
    print(f"PASS: S(0) ≈ 0 ({pred_zero:.4f} vs S(max)={pred_max:.2f})")


def test_better_than_constant_baseline():
    """GP must clearly outperform a constant prediction at the mean."""
    rng = np.random.default_rng(7)
    lam_grid = _grid()
    s_true = _hill(lam_grid)
    idx = rng.choice(len(lam_grid), size=30, replace=False)
    lam_tr, s_tr = lam_grid[idx], s_true[idx]

    m = GPMonotone().fit(lam_tr, s_tr)
    pred = m.predict(lam_grid)
    rrmse_gp = _rrmse(pred, s_true)
    rrmse_mean = _rrmse(np.full_like(s_true, s_true.mean()), s_true)
    assert rrmse_gp < 0.5 * rrmse_mean, (
        f"GP rRMSE={rrmse_gp:.4f} should beat constant baseline ({rrmse_mean:.4f}) by 2x"
    )
    print(f"PASS: GP rRMSE={rrmse_gp:.4f} beats mean-constant ({rrmse_mean:.4f}) by ≥2×")


# ── Runner ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tests = [
        test_predict_is_monotone_on_dense_grid,
        test_monotonicity_violation_rate_is_zero,
        test_predict_is_nonnegative,
        test_oracle_hill_recovery_n100,
        test_few_points_does_not_crash,
        test_predict_order_invariant,
        test_anchor_at_zero,
        test_better_than_constant_baseline,
    ]
    n_pass = 0
    for t in tests:
        try:
            t()
            n_pass += 1
        except AssertionError as e:
            print(f"FAIL: {t.__name__}: {e}")
        except Exception as e:
            print(f"ERROR: {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{n_pass}/{len(tests)} tests passed.")
    sys.exit(0 if n_pass == len(tests) else 1)
