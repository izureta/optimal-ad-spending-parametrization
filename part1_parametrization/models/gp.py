"""
Gaussian Process spending model with monotonic projection.

Approach
--------
We fit an unconstrained Gaussian Process regression with RBF + white-noise
kernel (length-scale and noise level optimised via marginal likelihood, with
multiple random restarts), and then enforce monotonicity at predict time via
isotonic regression on the GP posterior mean.

Why a projection-based GP rather than the Riihimäki–Vehtari (2010) virtual-
derivative-observation approach? Two reasons:

1. Implementation: virtual-derivative GPs need a custom multi-output kernel and
   non-Gaussian likelihood (the derivative constraint is a half-normal). This
   is not in scikit-learn; it requires GPy or a manual EP/VI inference loop,
   which adds a substantial dependency for a marginal accuracy gain on this
   problem.

2. Empirical fit. On spending curves, the GP posterior mean is already nearly
   monotone for any sensible length scale (the underlying signal *is* almost
   monotone). The isotonic projection then corrects the residual non-monotone
   wiggles without distorting the fit elsewhere — the projection is L^2-closest
   monotone curve to the GP mean.

The resulting model adapts its effective complexity to the amount of available
data: with few observations the length-scale optimiser favours a smooth fit
close to the prior, and with abundant data it captures fine structure. This
property is the central reason GP was promised as a baseline in the proposal.
"""

import numpy as np
from typing import Optional

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.isotonic import IsotonicRegression

from .base import SpendingModel


class GPMonotone(SpendingModel):
    """Gaussian Process regression with post-hoc isotonic monotonic projection."""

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

        # Inputs and outputs are both rescaled to ~[0, 1] for numerical stability
        # of the GP optimiser. We undo the rescaling at predict time.
        self.lam_scale = max(float(np.max(lambdas)), 1e-9)
        self.s_scale = max(float(np.max(spends)), 1e-9)
        X = (lambdas / self.lam_scale).reshape(-1, 1)
        y = spends / self.s_scale

        # Kernel: amplitude * RBF + small white noise.
        # The amplitude C, length scale and noise are all optimised.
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

        # For the isotonic projection at predict time we keep the training
        # bounds: the projection is a 1-D operation on the sorted prediction.
        self.lam_min = float(np.min(lambdas))
        self.lam_max = float(np.max(lambdas))
        self._fitted = True
        return self

    def predict(self, lambdas: np.ndarray) -> np.ndarray:
        assert self._fitted, "Call fit() first"

        lam_arr = np.asarray(lambdas, dtype=float).ravel()

        # 1. GP posterior mean on the query points (sorted internally for the
        #    projection step, then un-sorted before return).
        order = np.argsort(lam_arr)
        X = (lam_arr[order] / self.lam_scale).reshape(-1, 1)
        y_gp = self.gp.predict(X) * self.s_scale

        # 2. Anchor: S(0) = 0 by definition. We prepend an x=0 anchor before
        #    projecting, which prevents the isotonic fit from being shifted by
        #    a slightly negative GP mean near zero.
        x_sorted = lam_arr[order]
        x_aug = np.concatenate([[0.0], x_sorted])
        y_aug = np.concatenate([[0.0], y_gp])

        # 3. Isotonic projection — L^2-closest non-decreasing curve. y_min=0
        #    additionally enforces non-negativity.
        iso = IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip")
        y_mono_aug = iso.fit_transform(x_aug, y_aug)
        y_mono = y_mono_aug[1:]  # drop the anchor

        # 4. Restore the original (unsorted) order
        out = np.empty_like(lam_arr)
        out[order] = y_mono
        return out

    @property
    def fitted_kernel_(self):
        """Useful for inspection: the optimised kernel after marginal-likelihood fit."""
        assert self._fitted
        return self.gp.kernel_

    def __repr__(self):
        if not self._fitted:
            return "GPMonotone(unfitted)"
        return f"GPMonotone(kernel={self.gp.kernel_})"
