import numpy as np
import pandas as pd
import catboost as cb
import lightgbm as lgb
from scipy.optimize import curve_fit

CTX = ['advertiser_id', 'budget', 'time_step_index',
       'cpc_upper', 'cpc_lower', 'qu', 'ql']
GROUP_KEYS = CTX
ALPHA_ANCHORS = np.geomspace(0.01, 100.0, 12)
LOG_ANCHORS = np.log(ALPHA_ANCHORS)
_CB_KW = dict(iterations=400, learning_rate=0.05, depth=6,
              loss_function='RMSE', verbose=0, random_seed=42)

def _cat_idx():
    return [CTX.index('advertiser_id')]

def _prep_ctx(ctx_df):
    X = ctx_df[CTX].copy()
    X['advertiser_id'] = X['advertiser_id'].astype(int).astype(str)
    return X

def _fit_catboost_multi(X, Y):
    models = []
    for j in range(Y.shape[1]):
        m = cb.CatBoostRegressor(cat_features=_cat_idx(), **_CB_KW)
        m.fit(X, Y[:, j])
        models.append(m)
    return models

def _hill(a, smax, K, n):
    return smax * a ** n / (K ** n + a ** n + 1e-30)

def _powerlaw(a, c, b):
    return c * np.power(np.maximum(a, 1e-12), b)

class _StructuralMeta:
    name = 'structural'
    n_params = 0

    def _fit_one(self, alpha, cost):
        raise NotImplementedError

    def _eval_one(self, params, alpha):
        raise NotImplementedError

    def fit(self, df):
        rowsX, rowsY = [], []
        for key, g in df.groupby(GROUP_KEYS):
            if len(g) < 3:
                continue
            g = g.sort_values('alpha')
            p = self._fit_one(g['alpha'].to_numpy(), g['pcost_sum'].to_numpy())
            rowsX.append(list(key)); rowsY.append(p)
        X = pd.DataFrame(rowsX, columns=CTX)
        X['advertiser_id'] = X['advertiser_id'].astype(int).astype(str)
        Y = np.asarray(rowsY, float)
        self.models = _fit_catboost_multi(X, Y)
        return self

    def predict_params(self, ctx_df):
        X = _prep_ctx(ctx_df)
        return np.column_stack([m.predict(X) for m in self.models])

    def eval_logcost(self, params, alpha):
        return self._eval_one(params, np.asarray(alpha, float))

    def predict(self, X):
        return self.eval_logcost(self.predict_params(X), X['alpha'].to_numpy())

class HillMeta(_StructuralMeta):
    name = 'HillMeta'; n_params = 3

    def _fit_one(self, alpha, cost):
        a = np.maximum(alpha, 1e-6); c = np.maximum(cost, 0.0)
        smax0 = max(c.max(), 1e-3); K0 = float(np.median(a))
        try:
            popt, _ = curve_fit(_hill, a, c, p0=[smax0, K0, 2.0],
                                bounds=([1e-6, 1e-6, 0.1], [1e12, 1e6, 20.0]),
                                maxfev=200)
        except Exception:
            popt = [smax0, K0, 2.0]
        return [np.log(popt[0] + 1e-9), np.log(popt[1] + 1e-9), np.log(popt[2] + 1e-9)]

    def _eval_one(self, params, alpha):
        smax = np.clip(np.exp(params[:, 0]), 1e-6, 1e12)
        K = np.clip(np.exp(params[:, 1]), 1e-6, 1e6)
        n = np.clip(np.exp(params[:, 2]), 0.1, 20.0)
        a = np.maximum(alpha, 1e-6)
        cost = smax * a ** n / (K ** n + a ** n + 1e-30)
        return np.log(np.maximum(cost, 0) + 1.0)

class PowerLawMeta(_StructuralMeta):
    name = 'PowerLawMeta'; n_params = 2

    def _fit_one(self, alpha, cost):
        a = np.maximum(alpha, 1e-6); c = np.maximum(cost, 1e-9)
        try:
            b, logc = np.polyfit(np.log(a), np.log(c), 1)
        except Exception:
            b, logc = 1.0, 0.0
        return [logc, b]

    def _eval_one(self, params, alpha):
        c = np.clip(np.exp(params[:, 0]), 1e-9, 1e12)
        b = np.clip(params[:, 1], 0.01, 10.0)
        cost = c * np.power(np.maximum(alpha, 1e-12), b)
        return np.log(np.maximum(cost, 0) + 1.0)

class PiecewisePLMeta(_StructuralMeta):
    name = 'PiecewisePLMeta'; n_params = 4

    def _fit_one(self, alpha, cost):
        a = np.maximum(alpha, 1e-6); c = np.maximum(cost, 1e-9)
        try:
            b0, logc0 = np.polyfit(np.log(a), np.log(c), 1)
        except Exception:
            b0, logc0 = 1.0, 0.0
        ab0 = float(np.median(a))

        def pw(x, a1, b1, lc2, alpha_b):
            a2 = np.exp(lc2)
            yb = a1 * alpha_b ** b1
            b2 = np.log(yb / a2 + 1e-12) / np.log(alpha_b + 1e-12)
            return np.where(x < alpha_b,
                            a1 * np.power(np.maximum(x, 1e-12), b1),
                            a2 * np.power(np.maximum(x, 1e-12), b2))
        try:
            popt, _ = curve_fit(pw, a, c, p0=[np.exp(logc0), b0, logc0, ab0],
                                bounds=([1e-6, 0.01, -20, 1e-6], [1e9, 10, 20, 1e6]),
                                maxfev=200)
        except Exception:
            popt = [np.exp(logc0), b0, logc0, ab0]
        return [np.log(popt[0] + 1e-9), popt[1], popt[2], np.log(popt[3] + 1e-9)]

    def _eval_one(self, params, alpha):
        a1 = np.clip(np.exp(params[:, 0]), 1e-9, 1e12)
        b1 = np.clip(params[:, 1], 0.01, 10.0)
        a2 = np.clip(np.exp(params[:, 2]), 1e-9, 1e12)
        ab = np.clip(np.exp(params[:, 3]), 1e-6, 1e6)
        yb = a1 * ab ** b1
        b2 = np.log(yb / a2 + 1e-12) / np.log(ab + 1e-12)
        a = np.maximum(alpha, 1e-12)
        cost = np.where(a < ab, a1 * a ** b1, a2 * a ** b2)
        return np.log(np.maximum(cost, 0) + 1.0)

class _AnchorMeta(_StructuralMeta):
    n_params = len(ALPHA_ANCHORS)

    def _fit_one(self, alpha, cost):
        la = np.log(np.maximum(alpha, 1e-10))
        y = np.log(np.maximum(cost, 0) + 1.0)
        return list(np.interp(LOG_ANCHORS, la, y, left=y[0], right=y[-1]))

    def _monotone(self, A):

        return np.maximum.accumulate(A, axis=1)

class SplineMeta(_AnchorMeta):
    name = 'SplineMeta'

    def _eval_one(self, params, alpha):
        A = self._monotone(params)
        la = np.clip(np.log(np.maximum(alpha, 1e-10)), LOG_ANCHORS[0], LOG_ANCHORS[-1])

        idx = np.clip(np.searchsorted(LOG_ANCHORS, la) - 1, 0, len(LOG_ANCHORS) - 2)
        x0, x1 = LOG_ANCHORS[idx], LOG_ANCHORS[idx + 1]
        w = (la - x0) / (x1 - x0)
        r = np.arange(A.shape[0])
        return np.maximum((1 - w) * A[r, idx] + w * A[r, idx + 1], 0.0)

def _matern25_smoother(x, ell=0.8, noise=0.05):
    d = np.abs(x[:, None] - x[None, :])
    r = np.sqrt(5.0) * d / ell
    K = (1.0 + r + r ** 2 / 3.0) * np.exp(-r)
    return K @ np.linalg.inv(K + noise * np.eye(len(x)))

class GPMeta(_AnchorMeta):
    name = 'GPMeta'
    _S = _matern25_smoother(LOG_ANCHORS)

    def _eval_one(self, params, alpha):
        A = params @ self._S.T
        A = self._monotone(A)
        la = np.clip(np.log(np.maximum(alpha, 1e-10)), LOG_ANCHORS[0], LOG_ANCHORS[-1])
        idx = np.clip(np.searchsorted(LOG_ANCHORS, la) - 1, 0, len(LOG_ANCHORS) - 2)
        x0, x1 = LOG_ANCHORS[idx], LOG_ANCHORS[idx + 1]
        w = (la - x0) / (x1 - x0)
        r = np.arange(A.shape[0])
        return np.maximum((1 - w) * A[r, idx] + w * A[r, idx + 1], 0.0)

DIRECT_FEATS = ['advertiser_id', 'budget', 'time_step_index', 'cpc_upper',
                'cpc_lower', 'p', 'qu', 'ql', 'alpha', 'beta']

class LightGBMDirect:
    name = 'LightGBM'

    def fit(self, df):
        X = df[DIRECT_FEATS].copy(); X['advertiser_id'] = X['advertiser_id'].astype(int)
        y = np.log(df['pcost_sum'].to_numpy() + 1.0)
        self.m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05,
                                   max_depth=8, num_leaves=120, verbosity=-1)
        self.m.fit(X, y, categorical_feature=['advertiser_id'])
        return self

    def predict(self, X):
        Xc = X[DIRECT_FEATS].copy(); Xc['advertiser_id'] = Xc['advertiser_id'].astype(int)
        return self.m.predict(Xc)

    def predict_np(self, A):
        return self.m.predict(A)

class CatBoostDirect:
    name = 'CatBoost'

    def fit(self, df):
        X = df[DIRECT_FEATS].copy(); X['advertiser_id'] = X['advertiser_id'].astype(int).astype(str)
        y = np.log(df['pcost_sum'].to_numpy() + 1.0)
        self.m = cb.CatBoostRegressor(cat_features=[0], **_CB_KW)
        self.m.fit(X, y)
        return self

    def predict(self, X):
        Xc = X[DIRECT_FEATS].copy(); Xc['advertiser_id'] = Xc['advertiser_id'].astype(int).astype(str)
        return self.m.predict(Xc)

    def predict_np(self, A):
        Xc = A.astype(object)
        Xc[:, 0] = A[:, 0].astype(int).astype(str)
        return self.m.predict(Xc)

ALL_CANDIDATES = {
    'LightGBM':       LightGBMDirect,
    'CatBoost':       CatBoostDirect,
    'HillMeta':       HillMeta,
    'PowerLawMeta':   PowerLawMeta,
    'PiecewisePLMeta': PiecewisePLMeta,
    'SplineMeta':     SplineMeta,
    'GPMeta':         GPMeta,
}
STRUCTURAL = {'HillMeta', 'PowerLawMeta', 'PiecewisePLMeta', 'SplineMeta', 'GPMeta'}
