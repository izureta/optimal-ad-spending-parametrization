import numpy as np
from typing import Optional

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.isotonic import IsotonicRegression

from .base import SpendingModel

class GPMonotone(SpendingModel):

    name = "gp_mono"

    def __init__(
        self,
        length_scale_bounds: tuple = (0.05, 5.0),
        noise_level_bounds: tuple = (1e-8, 1e-1),
        n_restarts: int = 3,
        random_state: Optional[int] = 0,
    ):
        self.length_scale_bounds = length_scale_bounds
        self.noise_level_bounds = noise_level_bounds
        self.n_restarts = n_restarts
        self.random_state = random_state
        self._fitted = False

    def fit(self, lambdas: np.ndarray, spends: np.ndarray) -> "GPMonotone":
        lambdas = np.asarray(lambdas, dtype=float).ravel()
        spends = np.asarray(spends, dtype=float).ravel()

        self.lam_scale = max(float(np.max(lambdas)), 1e-9)
        self.s_scale = max(float(np.max(spends)), 1e-9)
        X = (lambdas / self.lam_scale).reshape(-1, 1)
        y = spends / self.s_scale

        kernel = (
            C(1.0, (1e-3, 1e3))
            * RBF(length_scale=0.5, length_scale_bounds=self.length_scale_bounds)
            + WhiteKernel(noise_level=1e-4, noise_level_bounds=self.noise_level_bounds)
        )

        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=self.n_restarts,
            normalize_y=False,
            alpha=1e-8,
            random_state=self.random_state,
        )
        self.gp.fit(X, y)

        self.lam_min = float(np.min(lambdas))
        self.lam_max = float(np.max(lambdas))
        self._fitted = True
        return self

    def predict(self, lambdas: np.ndarray) -> np.ndarray:
        assert self._fitted, "Call fit() first"

        lam_arr = np.asarray(lambdas, dtype=float).ravel()

        order = np.argsort(lam_arr)
        X = (lam_arr[order] / self.lam_scale).reshape(-1, 1)
        y_gp = self.gp.predict(X) * self.s_scale

        x_sorted = lam_arr[order]
        x_aug = np.concatenate([[0.0], x_sorted])
        y_aug = np.concatenate([[0.0], y_gp])

        iso = IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip")
        y_mono_aug = iso.fit_transform(x_aug, y_aug)
        y_mono = y_mono_aug[1:]

        out = np.empty_like(lam_arr)
        out[order] = y_mono
        return out

    @property
    def fitted_kernel_(self):
        assert self._fitted
        return self.gp.kernel_

    def __repr__(self):
        if not self._fitted:
            return "GPMonotone(unfitted)"
        return f"GPMonotone(kernel={self.gp.kernel_})"
