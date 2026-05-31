"""Base interface for all spending function models."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional


class SpendingModel(ABC):

    name: str = "base"

    @abstractmethod
    def fit(self, lambdas: np.ndarray, spends: np.ndarray) -> "SpendingModel":
        """Fit model to (lambda, spend) training points. Returns self."""

    @abstractmethod
    def predict(self, lambdas: np.ndarray) -> np.ndarray:
        """Predict spend at given lambda values."""

    def monotonicity_violation_rate(self, lambdas: np.ndarray) -> float:
        """Fraction of consecutive pairs where prediction decreases."""
        lam_sorted = np.sort(lambdas)
        pred = self.predict(lam_sorted)
        violations = np.sum(np.diff(pred) < -1e-9)
        return violations / max(len(pred) - 1, 1)

    def rmse(self, lambdas: np.ndarray, spends: np.ndarray) -> float:
        pred = self.predict(lambdas)
        return float(np.sqrt(np.mean((pred - spends) ** 2)))

    def mae(self, lambdas: np.ndarray, spends: np.ndarray) -> float:
        pred = self.predict(lambdas)
        return float(np.mean(np.abs(pred - spends)))

    def relative_rmse(self, lambdas: np.ndarray, spends: np.ndarray) -> float:
        pred = self.predict(lambdas)
        denom = np.mean(spends) + 1e-9
        return float(np.sqrt(np.mean((pred - spends) ** 2)) / denom)

    def weighted_relative_rmse(
        self,
        lambdas: np.ndarray,
        spends: np.ndarray,
        lam_center: float,
        sigma: Optional[float] = None,
    ) -> float:
        """rRMSE weighted by Gaussian centered at lam_center (production lambda).
        sigma defaults to 0.3 * lam_center."""
        if sigma is None:
            sigma = 0.3 * lam_center + 1e-9
        pred = self.predict(lambdas)
        w = np.exp(-0.5 * ((lambdas - lam_center) / sigma) ** 2)
        w = w / (w.sum() + 1e-9)
        denom = np.mean(spends) + 1e-9
        return float(np.sqrt(np.sum(w * (pred - spends) ** 2)) / denom)

    def budget_inversion_errors(
        self,
        lam_grid: np.ndarray,
        s_true: np.ndarray,
        n_points: int = 80,
    ) -> tuple:
        """
        Budget inversion accuracy.

        For each target budget B in [5%, 95%] of S_true_max:
          1. Invert model curve: λ* = S_model^{-1}(B)  via np.interp
          2. Look up actual spend: S_true(λ*)           via np.interp
          3. Relative error: (S_true(λ*) - B) / B

        Returns (budget_fractions, relative_errors) arrays of length n_points.
        budget_fractions ∈ (0, 1) are fractions of the max daily spend.
        """
        pred = self.predict(lam_grid)
        s_max = s_true.max()

        fracs = np.linspace(0.05, 0.95, n_points)
        targets = fracs * s_max

        lam_star = np.interp(targets, pred, lam_grid)
        s_actual = np.interp(lam_star, lam_grid, s_true)
        errors   = (s_actual - targets) / (targets + 1e-9)

        return fracs, errors
