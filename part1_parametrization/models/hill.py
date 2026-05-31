"""
Hill function: S(lambda) = S_max * lambda^n / (K^n + lambda^n)

Three parameters (S_max, K, n).
- S_max: saturation spend
- K: half-saturation point (lambda where S = S_max/2)
- n: Hill coefficient (steepness)

Motivated by auction winning-rate literature (Zhang et al. 2014).
Captures saturation in second-price auctions.
"""

import numpy as np
from scipy.optimize import curve_fit
from .base import SpendingModel


def _hill(lam, s_max, K, n):
    lam_n = np.power(np.maximum(lam, 0), n)
    K_n = np.power(K, n)
    return s_max * lam_n / (K_n + lam_n + 1e-30)


class Hill(SpendingModel):

    name = "hill"

    def __init__(self):
        self.s_max = None
        self.K = None
        self.n = None
        self._fitted = False

    def fit(self, lambdas: np.ndarray, spends: np.ndarray) -> "Hill":
        s_max0 = spends.max() * 1.2
        K0 = lambdas[np.argmin(np.abs(spends - spends.max() / 2))]
        K0 = max(K0, 1e-6)
        n0 = 1.5

        try:
            (self.s_max, self.K, self.n), _ = curve_fit(
                _hill, lambdas, spends,
                p0=[s_max0, K0, n0],
                bounds=([1e-6, 1e-6, 0.1], [1e9, 1e6, 20.0]),
                maxfev=10000,
            )
        except RuntimeError:
            self.s_max, self.K, self.n = s_max0, K0, n0

        self._fitted = True
        return self

    def predict(self, lambdas: np.ndarray) -> np.ndarray:
        assert self._fitted, "Call fit() first"
        return _hill(lambdas, self.s_max, self.K, self.n)

    def __repr__(self):
        if self._fitted:
            return f"Hill(S_max={self.s_max:.4g}, K={self.K:.4g}, n={self.n:.4g})"
        return "Hill(unfitted)"
