"""
Piecewise power-law: two segments with C0 continuity at breakpoint λ_b.

  S(λ) = a * λ^α₁                              if λ ≤ λ_b
  S(λ) = a * λ_b^α₁ * (λ / λ_b)^α₂            if λ > λ_b

4 parameters: a, α₁, α₂, λ_b.
Continuity enforced by construction — no penalty needed.

Rationale: different competitive regimes below/above production lambda.
Low bids → steep growth (winning new impressions).
High bids → shallower slope (market nearly saturated).
"""

import numpy as np
from scipy.optimize import curve_fit, differential_evolution
from .base import SpendingModel


def _piecewise_pw(lam, a, alpha1, alpha2, lam_b):
    lam = np.maximum(lam, 1e-12)
    lam_b = max(lam_b, 1e-6)
    left  = a * lam**alpha1
    # continuity: at lam_b left = right
    a2    = a * lam_b**alpha1
    right = a2 * (lam / lam_b)**alpha2
    return np.where(lam <= lam_b, left, right)


class PiecewisePowerLaw(SpendingModel):

    name = "piecewise_pl"

    def __init__(self):
        self.params = None
        self._fitted = False

    def fit(self, lambdas: np.ndarray, spends: np.ndarray) -> "PiecewisePowerLaw":
        lam_min, lam_max = lambdas.min(), lambdas.max()
        s_max = max(spends.max(), 1e-9)
        self._s_max_train = s_max
        self._lam_max_train = lam_max

        bounds = [
            (1e-9, s_max * 10),    # a
            (0.1,  5.0),           # alpha1
            (0.0,  3.0),           # alpha2 — kept low to prevent extrapolation overflow
            (lam_min + 1e-6, lam_max - 1e-6),  # lam_b
        ]

        def objective(p):
            pred = _piecewise_pw(lambdas, *p)
            return np.mean((pred - spends) ** 2)

        # global search to avoid local minima from breakpoint placement
        result = differential_evolution(
            objective, bounds, seed=42,
            maxiter=300, tol=1e-6, popsize=10,
        )
        self.params = result.x
        self._fitted = True
        return self

    def predict(self, lambdas: np.ndarray) -> np.ndarray:
        assert self._fitted
        pred = _piecewise_pw(lambdas, *self.params)
        # cap extrapolation: spend can't exceed ~50× max training spend
        return np.clip(pred, 0.0, self._s_max_train * 50)

    def __repr__(self):
        if self._fitted:
            a, a1, a2, lb = self.params
            return f"PiecewisePL(a={a:.3g}, α1={a1:.3g}, α2={a2:.3g}, λ_b={lb:.3g})"
        return "PiecewisePL(unfitted)"
