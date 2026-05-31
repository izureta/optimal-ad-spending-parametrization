"""GPMetaAlpha cost predictor for BiCB, with anchor caching support.

Context features (NO alpha, NO beta) so anchors are constant across the
binary search over p at inference:
    advertiser_id (cat), budget, time_step_index, cpc_upper, cpc_lower, qu, ql
The base CatBoost predicts log(cost+1) at 12 log-alpha anchors; a monotone
PCHIP spline interpolates along alpha. Anchors can be predicted once per
(context) and reused for all alpha — see predict_anchor_matrix().
"""
import numpy as np
import pandas as pd
import catboost as cb
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression

CTX = ['advertiser_id', 'budget', 'time_step_index',
       'cpc_upper', 'cpc_lower', 'qu', 'ql']
ALPHA_ANCHORS = np.geomspace(0.01, 100.0, 12)
LOG_ANCHORS   = np.log(ALPHA_ANCHORS)


class GPMetaAlpha:
    name = 'gp_meta_alpha'

    def __init__(self, iterations=500, depth=6, lr=0.05):
        self.iterations, self.depth, self.lr = iterations, depth, lr

    # ── training ──────────────────────────────────────────────────────
    def fit(self, df):
        keys = CTX
        rows_X, rows_Y = [], []
        gb = df.groupby(keys)
        for key, g in gb:
            if len(g) < 3:
                continue
            g = g.sort_values('alpha')
            la = np.log(np.maximum(g['alpha'].to_numpy(), 1e-10))
            y  = np.log(g['pcost_sum'].to_numpy() + 1.0)
            y_anc = np.interp(LOG_ANCHORS, la, y, left=y[0], right=y[-1])
            rows_X.append(list(key))
            rows_Y.append(y_anc)
        X = pd.DataFrame(rows_X, columns=CTX)
        X['advertiser_id'] = X['advertiser_id'].astype(int).astype(str)
        Y = np.array(rows_Y)
        self._models = []
        for k in range(len(ALPHA_ANCHORS)):
            m = cb.CatBoostRegressor(
                iterations=self.iterations, learning_rate=self.lr,
                depth=self.depth, loss_function='RMSE', verbose=0,
                random_seed=42,
                cat_features=[CTX.index('advertiser_id')])
            m.fit(X, Y[:, k])
            self._models.append(m)
        return self

    # ── inference ─────────────────────────────────────────────────────
    def predict_anchor_matrix(self, ctx_df):
        """Return (n_rows, 12) matrix of log(cost+1) at the alpha anchors,
        monotonised along alpha. ctx_df has CTX columns."""
        Xc = ctx_df[CTX].copy()
        Xc['advertiser_id'] = Xc['advertiser_id'].astype(int).astype(str)
        A = np.column_stack([m.predict(Xc) for m in self._models])  # (n,12)
        # PAV-monotonise each row along alpha
        iso = IsotonicRegression(increasing=True, out_of_bounds='clip')
        for i in range(A.shape[0]):
            A[i] = iso.fit_transform(LOG_ANCHORS, A[i])
        return A

    def predict_logcost_at_alpha(self, anchor_matrix, alpha_per_row):
        """Given precomputed anchors (n,12) and one alpha per row, return
        log(cost+1). Vectorised piecewise-linear interpolation in log-alpha
        between the (already PAV-monotone) anchors. Queries are clamped to the
        anchor range (below smallest -> ~0, above largest -> saturation),
        matching the physical shape of S(alpha). The interpolant is continuous
        in alpha (unlike the piecewise-constant gradient-boosting baseline),
        which is the property that stabilises BiCB's projected gradient descent.
        Matches the lgb.Booster.predict interface (caller applies exp(.)-1)."""
        A = anchor_matrix
        n = A.shape[0]
        la = np.clip(np.log(np.maximum(alpha_per_row, 1e-10)),
                     LOG_ANCHORS[0], LOG_ANCHORS[-1])
        idx = np.clip(np.searchsorted(LOG_ANCHORS, la) - 1, 0, len(LOG_ANCHORS) - 2)
        x0 = LOG_ANCHORS[idx]; x1 = LOG_ANCHORS[idx + 1]
        w = (la - x0) / (x1 - x0)
        rows = np.arange(n)
        y0 = A[rows, idx]; y1 = A[rows, idx + 1]
        return np.maximum((1.0 - w) * y0 + w * y1, 0.0)

    def predict(self, X):
        """Return log(cost+1) for a feature dataframe (must contain CTX+alpha).
        Drop-in for lgb.Booster.predict in bicb_bidding_strategy.py."""
        A = self.predict_anchor_matrix(X)
        return self.predict_logcost_at_alpha(A, X['alpha'].to_numpy())
