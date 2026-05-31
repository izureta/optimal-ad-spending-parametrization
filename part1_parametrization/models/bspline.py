import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from .base import SpendingModel

def _knot_sequence(lam_min: float, lam_max: float, n_interior: int, degree: int = 3):
    if n_interior > 0:
        interior = np.linspace(lam_min, lam_max, n_interior + 2)[1:-1]
    else:
        interior = np.array([])
    return np.concatenate([[lam_min] * (degree + 1), interior, [lam_max] * (degree + 1)])

def _ispline_matrix(x: np.ndarray, t: np.ndarray, degree: int = 3) -> np.ndarray:
    B = BSpline.design_matrix(x, t, degree).toarray()

    return np.cumsum(B[:, ::-1], axis=1)[:, ::-1]

def _fit(lam: np.ndarray, s: np.ndarray, n_interior: int, degree: int = 3):
    t = _knot_sequence(lam.min(), lam.max(), n_interior, degree)
    I = _ispline_matrix(lam, t, degree)
    coeffs, _ = nnls(I, s)
    return coeffs, t

def _cv_score(lam: np.ndarray, s: np.ndarray, n_interior: int,
              degree: int = 3, n_folds: int = 5) -> float:
    n = len(lam)
    fold_size = max(1, n // n_folds)
    errors = []
    for start in range(0, n, fold_size):
        val = np.zeros(n, dtype=bool)
        val[start:start + fold_size] = True
        tr = ~val
        if tr.sum() < n_interior + degree + 2:
            continue
        try:
            c, t = _fit(lam[tr], s[tr], n_interior, degree)

            x_val = np.clip(lam[val], lam[tr].min(), lam[tr].max())
            pred = _ispline_matrix(x_val, t, degree) @ c
            errors.append(np.mean((pred - s[val]) ** 2))
        except Exception:
            pass
    return float(np.mean(errors)) if errors else np.inf

class MonotoneSpline(SpendingModel):

    name = "mono_spline"
    _DEGREE = 3
    _MAX_K  = 8

    def __init__(self):
        self._coeffs      = None
        self._t           = None
        self._lam_min     = None
        self._lam_max     = None
        self._s_min       = None
        self._s_max       = None
        self._slope_left  = None
        self._slope_right = None
        self._n_knots     = None
        self._fitted      = False

    def fit(self, lambdas: np.ndarray, spends: np.ndarray) -> "MonotoneSpline":
        order = np.argsort(lambdas)
        lam, s = lambdas[order], spends[order]
        n = len(lam)
        d = self._DEGREE

        max_k = min(self._MAX_K, max(0, (n - d - 1) // 2))

        best_k, best_score = 0, np.inf
        for k in range(0, max_k + 1):
            if n < k + d + 2:
                break
            score = _cv_score(lam, s, k, d)
            if score < best_score:
                best_score, best_k = score, k

        self._n_knots = best_k
        self._coeffs, self._t = _fit(lam, s, best_k, d)
        self._lam_min, self._lam_max = lam[0], lam[-1]

        eps = max((self._lam_max - self._lam_min) * 0.01, 1e-6)
        def _pred_at(x_arr):
            return _ispline_matrix(x_arr, self._t, d) @ self._coeffs

        vals_left  = _pred_at(np.array([self._lam_min,       self._lam_min + eps]))
        vals_right = _pred_at(np.array([self._lam_max - eps, self._lam_max      ]))

        self._s_min       = vals_left[0]
        self._s_max       = vals_right[1]
        self._slope_left  = (vals_left[1]  - vals_left[0])  / eps
        self._slope_right = (vals_right[1] - vals_right[0]) / eps

        self._fitted = True
        return self

    def predict(self, lambdas: np.ndarray) -> np.ndarray:
        assert self._fitted
        result = np.zeros(len(lambdas), dtype=float)

        inside = (lambdas >= self._lam_min) & (lambdas <= self._lam_max)
        if inside.any():
            result[inside] = _ispline_matrix(lambdas[inside], self._t, self._DEGREE) @ self._coeffs

        left  = lambdas < self._lam_min
        right = lambdas > self._lam_max
        result[left]  = self._s_min + self._slope_left  * (lambdas[left]  - self._lam_min)
        result[right] = self._s_max + self._slope_right * (lambdas[right] - self._lam_max)

        return np.maximum(result, 0.0)

    def __repr__(self):
        if self._fitted:
            return (f"MonotoneISpline(K={self._n_knots}, "
                    f"degree={self._DEGREE}, params={len(self._coeffs)})")
        return "MonotoneISpline(unfitted)"
