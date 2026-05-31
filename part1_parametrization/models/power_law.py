"""
Power-law parameterization: S(lambda) = a * lambda^alpha

Two parameters (a, alpha). No saturation — baseline for first-price auctions.
Fit via scipy curve_fit with bounds to enforce a > 0, alpha > 0.
"""

import numpy as np
from scipy.optimize import curve_fit
from .base import SpendingModel


def _power_law(lam, a, alpha):
    return a * np.power(lam, alpha)


class PowerLaw(SpendingModel):

    name = "power_law"

    def __init__(self):
        self.a = None
        self.alpha = None
        self._fitted = False

    def fit(self, lambdas: np.ndarray, spends: np.ndarray) -> "PowerLaw":
        # filter out zero lambda to avoid log issues
        mask = lambdas > 0
        lam, s = lambdas[mask], spends[mask]

        # rough initial guess from log-log regression
        log_lam = np.log(lam + 1e-12)
        log_s = np.log(s + 1e-12)
        alpha0 = np.polyfit(log_lam, log_s, 1)[0]
        alpha0 = np.clip(alpha0, 0.1, 5.0)
        a0 = np.exp(np.mean(log_s - alpha0 * log_lam))

        try:
            (self.a, self.alpha), _ = curve_fit(
                _power_law, lam, s,
                p0=[a0, alpha0],
                bounds=([1e-12, 0.01], [1e9, 10.0]),
                maxfev=5000,
            )
        except RuntimeError:
            self.a, self.alpha = a0, alpha0

        self._fitted = True
        return self

    def predict(self, lambdas: np.ndarray) -> np.ndarray:
        assert self._fitted, "Call fit() first"
        return self.a * np.power(np.maximum(lambdas, 0), self.alpha)

    def __repr__(self):
        if self._fitted:
            return f"PowerLaw(a={self.a:.4g}, α={self.alpha:.4g})"
        return "PowerLaw(unfitted)"
