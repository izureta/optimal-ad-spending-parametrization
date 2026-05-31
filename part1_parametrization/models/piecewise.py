import numpy as np
from scipy.optimize import curve_fit, differential_evolution
from .base import SpendingModel

def _piecewise_pw(lam, a, alpha1, alpha2, lam_b):
    lam = np.maximum(lam, 1e-12)
    lam_b = max(lam_b, 1e-6)
    left  = a * lam**alpha1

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
            (1e-9, s_max * 10),
            (0.1,  5.0),
            (0.0,  3.0),
            (lam_min + 1e-6, lam_max - 1e-6),
        ]

        def objective(p):
            pred = _piecewise_pw(lambdas, *p)
            return np.mean((pred - spends) ** 2)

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

        return np.clip(pred, 0.0, self._s_max_train * 50)

    def __repr__(self):
        if self._fitted:
            a, a1, a2, lb = self.params
            return f"PiecewisePL(a={a:.3g}, α1={a1:.3g}, α2={a2:.3g}, λ_b={lb:.3g})"
        return "PiecewisePL(unfitted)"
