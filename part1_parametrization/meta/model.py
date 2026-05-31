"""
Meta-model: predicts Hill(K, n, S_max) from advertiser/market features.

Two variants:
  - Ridge   : linear baseline (interpretable)
  - MLP     : 2-layer neural network (sklearn MLPRegressor)

Both trained with LOO-CV on 38 advertisers.
Targets are in log-space; predictions are exponentiated back.
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from .features import FEATURE_COLS, TARGET_COLS_HILL


def _make_arrays(records):
    X = np.array([[r['features'][c] for c in FEATURE_COLS] for r in records])
    y = np.array([[r[c] for c in TARGET_COLS_HILL] for r in records])
    return X, y


def _recover_hill_params(log_preds, lam_prod, pv_mean, n_impressions):
    """Invert log-space predictions → (K, n, S_max)."""
    log_K_norm, log_n, log_smax_norm = log_preds
    K     = np.exp(log_K_norm) * lam_prod
    n     = np.exp(log_n)
    S_max = np.exp(log_smax_norm) * (n_impressions * lam_prod * pv_mean + 1e-9)
    # clamp to sane ranges
    K     = np.clip(K, 1e-3, lam_prod * 10)
    n     = np.clip(n, 0.5, 15.0)
    S_max = np.clip(S_max, 1e-3, 1e9)
    return float(K), float(n), float(S_max)


class MetaModel:
    """
    Wrapper that trains Ridge or MLP to predict Hill params from market features,
    evaluated with Leave-One-Out CV.

    Parameters
    ----------
    kind : 'ridge' | 'mlp'
    """

    def __init__(self, kind='mlp'):
        self.kind = kind
        self._pipeline = None

    def _build_pipeline(self):
        if self.kind == 'ridge':
            est = Ridge(alpha=1.0)
        else:
            est = MLPRegressor(
                hidden_layer_sizes=(32, 16),
                activation='relu',
                max_iter=2000,
                random_state=42,
                alpha=0.01,       # L2
                learning_rate_init=1e-3,
            )
        return Pipeline([('scaler', StandardScaler()), ('est', est)])

    def fit(self, records):
        """Train on all records."""
        X, y = _make_arrays(records)
        self._pipeline = self._build_pipeline()
        self._pipeline.fit(X, y)
        self._records = records
        return self

    def predict_params(self, features: dict, lam_prod: float,
                       pv_mean: float, n_impressions: int):
        """Predict Hill (K, n, S_max) from a feature dict."""
        x = np.array([[features[c] for c in FEATURE_COLS]])
        log_pred = self._pipeline.predict(x)[0]
        return _recover_hill_params(log_pred, lam_prod, pv_mean, n_impressions)

    def loo_cv(self, records, hill_cls, lam_grid_fn, s_true_fn, wrrmse_fn):
        """
        Leave-One-Out CV.

        For each held-out advertiser:
          1. Train on remaining n-1 advertisers
          2. Predict Hill params for held-out
          3. Reconstruct curve, compute rRMSE and wrRMSE vs oracle

        Returns list of dicts with per-adv results.
        """
        results = []
        n = len(records)
        for i in range(n):
            held = records[i]
            train = [r for j, r in enumerate(records) if j != i]

            pipe = self._build_pipeline()
            X_tr, y_tr = _make_arrays(train)
            pipe.fit(X_tr, y_tr)

            x_val = np.array([[held['features'][c] for c in FEATURE_COLS]])
            log_pred = pipe.predict(x_val)[0]

            lp        = held['lam_prod']
            pv_mean   = held['features']['pv_mean']
            n_imp     = 499976  # constant in AuctionNet
            K, n_pred, smax = _recover_hill_params(log_pred, lp, pv_mean, n_imp)

            # build predicted Hill model (set params manually)
            h_pred = hill_cls()
            h_pred.s_max   = smax
            h_pred.K       = K
            h_pred.n       = n_pred
            h_pred._fitted = True

            lam_gt, s_gt = lam_grid_fn(held['adv_id'])
            rrmse  = h_pred.relative_rmse(lam_gt, s_gt)
            wrrmse = wrrmse_fn(h_pred, lam_gt, s_gt, lp)

            # oracle Hill for comparison
            h_oracle = hill_cls()
            h_oracle.s_max   = held['hill_smax']
            h_oracle.K       = held['hill_K']
            h_oracle.n       = held['hill_n']
            h_oracle._fitted = True
            oracle_rrmse  = h_oracle.relative_rmse(lam_gt, s_gt)
            oracle_wrrmse = wrrmse_fn(h_oracle, lam_gt, s_gt, lp)

            results.append({
                'adv_id': held['adv_id'],
                'pred_K': K, 'pred_n': n_pred, 'pred_smax': smax,
                'true_K': held['hill_K'], 'true_n': held['hill_n'],
                'true_smax': held['hill_smax'],
                'rRMSE_meta':   rrmse,
                'wrRMSE_meta':  wrrmse,
                'rRMSE_oracle': oracle_rrmse,
                'wrRMSE_oracle': oracle_wrrmse,
            })
            print(f'  adv {int(held["adv_id"]):2d}  meta wrRMSE={wrrmse:.4f}  oracle wrRMSE={oracle_wrrmse:.4f}')

        return results
