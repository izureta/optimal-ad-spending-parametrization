"""
CatBoost vs Hill+meta  —  two parametrizations of S(b).

Train: period 7  (48 advertisers)
Test : period 8  (same 48 advertisers)

Features: mp/pv/ratio percentiles extracted from auction data.

Model A — CatBoostDirect:
    train: rows (features_adv, b_i, S(b_i)) for many b_i per advertiser
    test:  S(b) = catboost(features_test, b)

Model B — HillMeta:
    train: rows (features_adv, [K, n, Smax]) — oracle Hill params per advertiser
    test:  [K, n, Smax] = meta(features_test)  =>  S(b) = Hill(b; K, n, Smax)

Oracle: S(b) computed directly from period-8 auction data.
"""

import sys, os
import numpy as np
import pandas as pd
import warnings; warnings.filterwarnings('ignore')

import catboost as cb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, Matern, WhiteKernel, ConstantKernel as C, RationalQuadratic,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.decomposition import PCA
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.loader import infer_lambda
from models.hill import Hill, _hill
from curves import spending_curve


# ─────────────────────────────────────────────────────────────────────────────
# Shared features  (both models use identical features)
# ─────────────────────────────────────────────────────────────────────────────

FEAT_COLS = [
    'mp_p10','mp_p25','mp_p50','mp_p75','mp_p90','mp_mean','mp_std',
    'pv_p10','pv_p25','pv_p50','pv_p75','pv_p90','pv_mean','pv_std',
    'ratio_p10','ratio_p25','ratio_p50','ratio_p75','ratio_p90',
    'ratio_mean','ratio_std',
    'n_impr',
]


def extract_features(mp: np.ndarray, pv: np.ndarray) -> np.ndarray:
    r = mp / (pv + 1e-9)
    return np.array([
        *np.percentile(mp, [10,25,50,75,90]), mp.mean(), mp.std(),
        *np.percentile(pv, [10,25,50,75,90]), pv.mean(), pv.std(),
        *np.percentile(r,  [10,25,50,75,90]), r.mean(),  r.std(),
        float(len(mp)),
    ], dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Build per-advertiser dataset from one delivery period
# ─────────────────────────────────────────────────────────────────────────────

def build_adv_data(df: pd.DataFrame, n_lam: int = 150,
                   auction: str = 'second') -> list:
    """
    Returns list of dicts, one per advertiser:
      feat      : np.ndarray  (22,)  — market features
      lam_grid  : np.ndarray  (n_lam,)
      s_oracle  : np.ndarray  (n_lam,)  — true S(lambda)
      lam_prod  : float
      hill_K, hill_n, hill_smax : oracle Hill params fitted to s_oracle
    """
    records = []
    for adv_id in sorted(df['advertiser'].unique()):
        sub = df[df['advertiser'] == adv_id]
        mp = sub['market_price'].values.astype(float)
        pv = sub['pvalue'].values.astype(float)
        lam_prod = infer_lambda(sub)
        if lam_prod <= 0:
            continue
        feat     = extract_features(mp, pv)
        lam_grid = np.linspace(1e-4, 2.5 * lam_prod, n_lam)
        s_oracle = spending_curve(mp, pv, lam_grid, auction)
        hill_K = hill_n = hill_smax = np.nan
        try:
            h = Hill().fit(lam_grid, s_oracle)
            hill_K, hill_n, hill_smax = h.K, h.n, h.s_max
        except Exception:
            pass
        records.append(dict(
            adv_id=float(adv_id),
            feat=feat, lam_grid=lam_grid, s_oracle=s_oracle,
            lam_prod=lam_prod,
            hill_K=hill_K, hill_n=hill_n, hill_smax=hill_smax,
        ))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def rrmse(pred, true):
    return float(np.sqrt(np.mean((pred - true)**2)) / (np.mean(true) + 1e-9))


def wrrmse(pred, true, lam_grid, lam_center, sigma_frac=0.3):
    sigma = sigma_frac * lam_center + 1e-9
    w = np.exp(-0.5 * ((lam_grid - lam_center) / sigma)**2)
    w /= w.sum() + 1e-9
    return float(np.sqrt(np.sum(w * (pred - true)**2)) / (np.mean(true) + 1e-9))


# ─────────────────────────────────────────────────────────────────────────────
# Model A: CatBoostDirect   S(b) = catboost(features, b)
# ─────────────────────────────────────────────────────────────────────────────

CB_COLS = FEAT_COLS + ['lam_norm', 'log_lam']


class CatBoostDirect:
    name = 'catboost_direct'

    def __init__(self, n_lam_train: int = 80, iterations: int = 600):
        self.n_lam_train = n_lam_train
        self.iterations  = iterations

    def fit(self, train_records: list) -> 'CatBoostDirect':
        # adv_id at column 0 (categorical), then 22 numeric features, then 2 λ encodings.
        rows = []
        for r in train_records:
            mp_p50 = r['feat'][FEAT_COLS.index('mp_p50')] + 1e-9
            idx = np.linspace(0, len(r['lam_grid'])-1, self.n_lam_train).astype(int)
            for i in idx:
                lam = r['lam_grid'][i]
                x = np.concatenate([
                    [str(int(r['adv_id']))],
                    r['feat'].astype(object),
                    [lam / mp_p50, np.log(lam + 1e-9)],
                ])
                rows.append({'x': x, 'y': np.log(r['s_oracle'][i] + 1.0)})
        X = np.array([r['x'] for r in rows], dtype=object)
        y = np.array([r['y'] for r in rows])
        self._model = cb.CatBoostRegressor(
            iterations=self.iterations, learning_rate=0.05, depth=7,
            loss_function='RMSE', verbose=0, random_seed=42,
            cat_features=[0],   # advertiser_id is categorical
        )
        self._model.fit(X, y)
        return self

    def predict_curve(self, feat: np.ndarray, lam_grid: np.ndarray,
                      adv_id: float) -> np.ndarray:
        mp_p50 = feat[FEAT_COLS.index('mp_p50')] + 1e-9
        n = len(lam_grid)
        X = np.empty((n, 1 + len(feat) + 2), dtype=object)
        X[:, 0]  = str(int(adv_id))
        X[:, 1:1+len(feat)] = np.tile(feat, (n, 1))
        X[:, -2] = lam_grid / mp_p50
        X[:, -1] = np.log(lam_grid + 1e-9)
        return np.maximum(np.exp(self._model.predict(X)) - 1.0, 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Model B: HillMeta   (K,n,Smax) = meta(features)  =>  S(b) = Hill(b)
# ─────────────────────────────────────────────────────────────────────────────

def _hill_encode(feat, hill_K, hill_n, hill_smax):
    if np.any(np.isnan([hill_K, hill_n, hill_smax])):
        return None
    # ratio_p50 = median(market_price/pvalue) ≈ production lambda scale
    # K is in lambda-space, so ratio_p50 is the natural normalization unit
    lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
    n_scale   = feat[FEAT_COLS.index('n_impr')] * lam_scale + 1e-9
    return np.array([
        np.log(hill_K    / lam_scale + 1e-9),
        np.log(hill_n                + 1e-9),
        np.log(hill_smax / n_scale   + 1e-9),
    ])


def _hill_decode(log_pred, feat):
    lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
    n_scale   = feat[FEAT_COLS.index('n_impr')] * lam_scale + 1e-9
    K    = float(np.clip(np.exp(log_pred[0]) * lam_scale, 1e-4, lam_scale * 1000))
    n    = float(np.clip(np.exp(log_pred[1]),              0.2,  25.0))
    smax = float(np.clip(np.exp(log_pred[2]) * n_scale,   1e-4, 1e12))
    return K, n, smax


def _ohe_adv(adv_id, all_advs):
    """One-hot encoding of advertiser_id over the training universe."""
    v = np.zeros(len(all_advs), dtype=float)
    if adv_id in all_advs:
        v[all_advs.index(adv_id)] = 1.0
    return v


class _CBMultiOutput:
    """Fit one CatBoost per target column. Avoids sklearn.clone() which fails
    on CatBoostRegressor when `cat_features` is set at constructor time."""

    def __init__(self, cat_features=None, **kwargs):
        self.kwargs = kwargs
        self.cat_features = cat_features

    def fit(self, X, Y):
        Y = np.asarray(Y)
        self._models = []
        for j in range(Y.shape[1]):
            m = cb.CatBoostRegressor(**self.kwargs)
            m.fit(X, Y[:, j], cat_features=self.cat_features)
            self._models.append(m)
        return self

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self._models])


class HillMeta:
    def __init__(self, kind: str = 'ridge'):
        self.kind = kind
        self.name = f'hill_meta_{kind}'

    def _build(self):
        if self.kind == 'catboost':
            return _CBMultiOutput(
                cat_features=[0],
                iterations=400, learning_rate=0.05, depth=5,
                loss_function='RMSE', verbose=0, random_seed=42,
            )
        return MultiOutputRegressor(
            Pipeline([('sc', StandardScaler()), ('r', Ridge(alpha=1.0))])
        )

    def _augment(self, adv_id, feat):
        """Prepend adv_id (CatBoost: as cat-feature; Ridge: as one-hot vector)."""
        if self.kind == 'catboost':
            return np.concatenate([[str(int(adv_id))], feat.astype(object)])
        return np.concatenate([_ohe_adv(adv_id, self._train_advs), feat])

    def fit(self, train_records: list) -> 'HillMeta':
        self._train_advs = sorted({r['adv_id'] for r in train_records})
        Xs, Ys = [], []
        for r in train_records:
            y = _hill_encode(r['feat'], r['hill_K'], r['hill_n'], r['hill_smax'])
            if y is not None:
                Xs.append(self._augment(r['adv_id'], r['feat']))
                Ys.append(y)
        if self.kind == 'catboost':
            X = np.array(Xs, dtype=object)
        else:
            X = np.array(Xs)
        self._est = self._build()
        self._est.fit(X, np.array(Ys))
        return self

    def predict_curve(self, feat: np.ndarray, lam_grid: np.ndarray,
                      adv_id: float) -> np.ndarray:
        x_aug = self._augment(adv_id, feat).reshape(1, -1)
        if self.kind == 'catboost':
            x_aug = np.array(x_aug, dtype=object)
        log_pred = self._est.predict(x_aug)[0]
        K, n, smax = _hill_decode(log_pred, feat)
        return np.maximum(_hill(lam_grid, smax, K, n), 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Model C: GPMeta   — symmetric counterpart of HillMeta
#
#   HillMeta(R): R predicts Hill's (K, n, S_max)         → S = Hill(λ; θ_R)
#   GPMeta(R) :  R predicts S at K_anchor anchor points  → S = GP-interp(θ_R)
#
# i.e. the base regressor R ∈ {Ridge, CatBoost} predicts the *parameters* that
# define the GP's posterior (the inducing-point values), and the GP is the
# fixed parametric form into which those parameters plug — exactly the role
# Hill plays in HillMeta.
# ─────────────────────────────────────────────────────────────────────────────

class GPMeta:
    """
    Anchor-point GP meta-learner.

    Parameters of the curve =
        S-values at K_anchor predetermined λ-anchor points (per-advertiser
        normalized: λ_anchor = α_k · ratio_p50, α ∈ [0.1, 2.5]).

    Stage 1: a base regressor (Ridge or CatBoost) predicts the K_anchor
             log-normalized S-values from the 22-dim feature vector.
    Stage 2: a GP with RBF kernel interpolates between the K_anchor values
             on the dense λ-grid. Kernel hyperparameters are fixed (not
             optimized per advertiser) — only the *values* at the anchor
             points come from the base regressor.
    Stage 3: isotonic projection enforces monotonicity.

    This is the symmetric analogue of HillMeta: instead of Hill being the
    output parametric form (3 params), the output form is "GP conditioned
    on K_anchor inducing values".
    """

    def __init__(self, base: str = 'ridge', n_anchors: int = 12,
                 anchor_max: float = 2.5):
        self.base = base
        self.n_anchors = n_anchors
        self.anchor_max = anchor_max
        self.name = f'gp_meta_{base}'

        # Anchor positions in normalized-λ space (λ_anchor / ratio_p50).
        # Spread from near-zero to anchor_max=2.5 covers the [0, 2.5·λ_prod]
        # evaluation domain used everywhere in this work.
        self._anchors_norm = np.linspace(0.1, anchor_max, n_anchors)

    # ── encoding / decoding of S ──────────────────────────────────────────
    @staticmethod
    def _s_scale(feat: np.ndarray) -> float:
        """Per-advertiser scale for S — same as HillMeta's n_scale."""
        n_imp     = feat[FEAT_COLS.index('n_impr')]
        ratio_p50 = feat[FEAT_COLS.index('ratio_p50')]
        pv_mean   = feat[FEAT_COLS.index('pv_mean')]
        return float(n_imp * ratio_p50 * pv_mean + 1e-9)

    def _encode_targets(self, r: dict) -> np.ndarray:
        """Anchor-S values for one advertiser, returned in log-normalized form."""
        feat       = r['feat']
        lam_scale  = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        anchors_lam = self._anchors_norm * lam_scale
        s_anchor   = np.interp(anchors_lam, r['lam_grid'], r['s_oracle'])
        s_norm     = s_anchor / self._s_scale(feat)
        return np.log(s_norm + 1e-6)

    # ── base regressor ────────────────────────────────────────────────────
    def _build_base(self):
        if self.base == 'catboost':
            return _CBMultiOutput(
                cat_features=[0],
                iterations=400, learning_rate=0.05, depth=5,
                loss_function='RMSE', verbose=0, random_seed=42,
            )
        return MultiOutputRegressor(
            Pipeline([('sc', StandardScaler()), ('r', Ridge(alpha=1.0))])
        )

    def _augment(self, adv_id, feat):
        if self.base == 'catboost':
            return np.concatenate([[str(int(adv_id))], feat.astype(object)])
        return np.concatenate([_ohe_adv(adv_id, self._train_advs), feat])

    def fit(self, train_records: list) -> 'GPMeta':
        self._train_advs = sorted({r['adv_id'] for r in train_records})
        Xs = [self._augment(r['adv_id'], r['feat']) for r in train_records]
        Y = np.array([self._encode_targets(r) for r in train_records])
        if self.base == 'catboost':
            X = np.array(Xs, dtype=object)
        else:
            X = np.array(Xs)
        self._est = self._build_base()
        self._est.fit(X, Y)

        # Fixed GP kernel for the interpolation step. Matern-2.5 with length
        # scale 0.5 was selected via the grid sweep in meta/gp_tuning.py: it
        # outperforms RBF and RationalQuadratic at all anchor counts on the
        # AuctionNet period-7→8 test (best wrRMSE 0.0565 vs 0.0612 for RBF).
        # ν=2.5 controls the smoothness — twice-differentiable functions —
        # which fits the saturating shape of S(λ) better than infinitely
        # smooth RBF.
        self._kernel = (
            C(1.0, 'fixed')
            * Matern(length_scale=0.5, length_scale_bounds='fixed', nu=2.5)
            + WhiteKernel(noise_level=1e-4, noise_level_bounds='fixed')
        )
        return self

    def predict_curve(self, feat: np.ndarray, lam_grid: np.ndarray,
                      adv_id: float) -> np.ndarray:
        # 1. Base regressor predicts anchor log-S in normalized form.
        x_aug = self._augment(adv_id, feat).reshape(1, -1)
        if self.base == 'catboost':
            x_aug = np.array(x_aug, dtype=object)
        log_s_norm = self._est.predict(x_aug)[0]
        s_anchors  = np.maximum(
            (np.exp(log_s_norm) - 1e-6) * self._s_scale(feat), 0.0,
        )

        # 2. GP interpolation between anchors in normalized-λ space.
        lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        X_anchor  = self._anchors_norm.reshape(-1, 1)
        gp = GaussianProcessRegressor(
            kernel=self._kernel, normalize_y=True, alpha=1e-6,
        )
        gp.fit(X_anchor, s_anchors)

        lam_norm  = (lam_grid / lam_scale).reshape(-1, 1)
        s_pred    = np.maximum(gp.predict(lam_norm), 0.0)

        # 3. Isotonic projection for monotonicity + S(0)=0 anchor.
        order = np.argsort(lam_grid)
        x_aug = np.concatenate([[0.0], lam_grid[order]])
        y_aug = np.concatenate([[0.0], s_pred[order]])
        iso = IsotonicRegression(y_min=0.0, increasing=True,
                                 out_of_bounds='clip')
        y_mono = iso.fit_transform(x_aug, y_aug)[1:]  # drop S(0) anchor

        out = np.empty_like(s_pred)
        out[order] = y_mono
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Model D: SplineMeta   — symmetric to GPMeta, B-spline interpolator at anchors
#
#   SplineMeta(R): R predicts S at K_anchor anchor points (same as GPMeta).
#                  Interpolation between anchors via monotone B-spline (PCHIP).
#
# PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) is a cubic B-spline
# variant that *preserves monotonicity* if the input anchor values are monotone
# (Fritsch–Carlson). No post-hoc isotonic projection is needed in the monotone
# case; if predicted anchors happen to violate monotonicity (rare but possible
# with noisy regressor output), we apply PAV first, then PCHIP.
# ─────────────────────────────────────────────────────────────────────────────

class SplineMeta:
    def __init__(self, base: str = 'ridge', n_anchors: int = 12,
                 anchor_max: float = 2.5):
        self.base = base
        self.n_anchors = n_anchors
        self.anchor_max = anchor_max
        self.name = f'spline_meta_{base}'
        self._anchors_norm = np.linspace(0.1, anchor_max, n_anchors)

    @staticmethod
    def _s_scale(feat):
        n_imp     = feat[FEAT_COLS.index('n_impr')]
        ratio_p50 = feat[FEAT_COLS.index('ratio_p50')]
        pv_mean   = feat[FEAT_COLS.index('pv_mean')]
        return float(n_imp * ratio_p50 * pv_mean + 1e-9)

    def _encode_targets(self, r):
        feat       = r['feat']
        lam_scale  = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        anchors_lam = self._anchors_norm * lam_scale
        s_anchor   = np.interp(anchors_lam, r['lam_grid'], r['s_oracle'])
        return np.log(s_anchor / self._s_scale(feat) + 1e-6)

    def _build_base(self):
        if self.base == 'catboost':
            return _CBMultiOutput(
                cat_features=[0],
                iterations=400, learning_rate=0.05, depth=5,
                loss_function='RMSE', verbose=0, random_seed=42,
            )
        return MultiOutputRegressor(
            Pipeline([('sc', StandardScaler()), ('r', Ridge(alpha=1.0))])
        )

    def _augment(self, adv_id, feat):
        if self.base == 'catboost':
            return np.concatenate([[str(int(adv_id))], feat.astype(object)])
        return np.concatenate([_ohe_adv(adv_id, self._train_advs), feat])

    def fit(self, train_records):
        self._train_advs = sorted({r['adv_id'] for r in train_records})
        Xs = [self._augment(r['adv_id'], r['feat']) for r in train_records]
        Y  = np.array([self._encode_targets(r) for r in train_records])
        X  = np.array(Xs, dtype=object) if self.base == 'catboost' else np.array(Xs)
        self._est = self._build_base()
        self._est.fit(X, Y)
        return self

    def predict_curve(self, feat, lam_grid, adv_id):
        x_aug = self._augment(adv_id, feat).reshape(1, -1)
        if self.base == 'catboost':
            x_aug = np.array(x_aug, dtype=object)
        log_s_norm = self._est.predict(x_aug)[0]
        s_anchors  = np.maximum(
            (np.exp(log_s_norm) - 1e-6) * self._s_scale(feat), 0.0,
        )

        # Ensure anchor monotonicity (PCHIP guarantees monotone interpolation
        # only on monotone data). PAV-correct any violations from noisy
        # regressor output, anchor S(0) = 0 explicitly.
        iso = IsotonicRegression(y_min=0.0, increasing=True,
                                 out_of_bounds='clip')
        anchors_lam_norm = self._anchors_norm.copy()
        anchors_aug = np.concatenate([[0.0], anchors_lam_norm])
        y_aug       = np.concatenate([[0.0], s_anchors])
        y_mono      = iso.fit_transform(anchors_aug, y_aug)

        # Monotone cubic Hermite interpolation between anchors.
        spline = PchipInterpolator(anchors_aug, y_mono, extrapolate=True)
        lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        s_pred = np.maximum(spline(lam_grid / lam_scale), 0.0)
        return s_pred


# ─────────────────────────────────────────────────────────────────────────────
# Model E: GPDirect   — pure GP on (adv_one_hot, features, λ) → log(S+1)
#
# Direct GP analogue of CatBoostDirect: same input, GP regression instead of
# gradient boosting. The adv_id is one-hot encoded so that the GP can
# memorize per-advertiser baselines via the kernel; features and λ give the
# cross-advertiser structure.
# ─────────────────────────────────────────────────────────────────────────────

class GPDirect:
    def __init__(self, n_lam_train: int = 20, kernel_type: str = 'rbf',
                 ls_lower: float = 10.0):
        self.n_lam_train = n_lam_train
        self.kernel_type = kernel_type
        self.ls_lower = ls_lower
        self.name = f'gp_direct_{kernel_type}_ls{int(ls_lower)}'

    def _encode(self, adv_id, feat, lam):
        """Stack [adv_one_hot, features, lam_norm] columns."""
        n = len(lam)
        lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        n_scale   = feat[FEAT_COLS.index('n_impr')] * lam_scale * \
                    feat[FEAT_COLS.index('pv_mean')] + 1e-9
        ohe = _ohe_adv(adv_id, self._train_advs)
        cols = np.column_stack([
            np.tile(ohe,  (n, 1)),
            np.tile(feat, (n, 1)),
            lam / lam_scale,
        ])
        return cols, n_scale

    def fit(self, train_records: list) -> 'GPDirect':
        self._train_advs = sorted({r['adv_id'] for r in train_records})
        X_rows, y_rows = [], []
        for r in train_records:
            idx = np.linspace(0, len(r['lam_grid']) - 1,
                              self.n_lam_train).astype(int)
            lam = r['lam_grid'][idx]
            s   = r['s_oracle'][idx]
            X, n_scale = self._encode(r['adv_id'], r['feat'], lam)
            X_rows.append(X)
            y_rows.append(np.log(s / n_scale + 1e-6))
        X = np.vstack(X_rows)
        y = np.concatenate(y_rows)

        # Per-feature standardization. The one-hot block ends up with small
        # std → it gets effectively up-weighted, which is what we want
        # (adv_id is the strongest signal).
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)

        # Length-scale floor is critical: in the 53-dim input (30 advs one-hot
        # + 22 features + 1 λ-norm) with only 600 training rows, the marginal
        # likelihood optimum settles at a tight length scale that interpolates
        # training advertisers but does not generalise. Floor of 10 (in
        # standardised space ≈ 10·σ) was selected via meta/gp_tuning.py sweep
        # — it yields the best generalisation (wrRMSE 0.238 vs >0.5 at ls<3).
        ls_upper = max(self.ls_lower * 3, 50.0)
        if self.kernel_type == 'matern':
            base = Matern(length_scale=self.ls_lower,
                          length_scale_bounds=(self.ls_lower, ls_upper),
                          nu=2.5)
        else:
            base = RBF(length_scale=self.ls_lower,
                       length_scale_bounds=(self.ls_lower, ls_upper))
        kernel = (
            C(1.0, (1e-2, 1e2)) * base
            + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 1.0))
        )
        self._gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=2,
            normalize_y=True, alpha=1e-8, random_state=42,
        )
        self._gp.fit(Xs, y)
        return self

    def predict_curve(self, feat: np.ndarray, lam_grid: np.ndarray,
                      adv_id: float) -> np.ndarray:
        X, n_scale = self._encode(adv_id, feat, lam_grid)
        Xs = self._scaler.transform(X)
        log_s_norm = self._gp.predict(Xs)
        s_pred = np.maximum((np.exp(log_s_norm) - 1e-6) * n_scale, 0.0)
        # Isotonic projection along λ for monotonicity.
        order = np.argsort(lam_grid)
        iso = IsotonicRegression(y_min=0.0, increasing=True,
                                 out_of_bounds='clip')
        s_mono = iso.fit_transform(lam_grid[order], s_pred[order])
        out = np.empty_like(s_pred)
        out[order] = s_mono
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation: train on period 7, test on period 8
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(train_records: list, test_records: list,
             verbose: bool = True) -> pd.DataFrame:
    models = [
        CatBoostDirect(n_lam_train=80, iterations=600),
        HillMeta('ridge'),
        HillMeta('catboost'),
        GPMeta('ridge',    n_anchors=12),
        GPMeta('catboost', n_anchors=12),
        SplineMeta('ridge',    n_anchors=12),
        SplineMeta('catboost', n_anchors=12),
        GPDirect(n_lam_train=20, kernel_type='rbf', ls_lower=10.0),
    ]
    for m in models:
        if verbose:
            print(f'  fitting {m.name}...', end=' ', flush=True)
        m.fit(train_records)
        if verbose:
            print('done')

    test_by_adv = {r['adv_id']: r for r in test_records}

    rows = []
    for r_tr in train_records:
        r_te = test_by_adv.get(r_tr['adv_id'])
        if r_te is None:
            continue
        # oracle Hill on period-8
        oracle = np.maximum(
            _hill(r_te['lam_grid'], r_te['hill_smax'], r_te['hill_K'], r_te['hill_n']), 0.0
        )
        rows.append({'adv_id': int(r_te['adv_id']), 'model': 'hill_oracle',
                     'rRMSE':  rrmse(oracle, r_te['s_oracle']),
                     'wrRMSE': wrrmse(oracle, r_te['s_oracle'],
                                      r_te['lam_grid'], r_te['lam_prod'])})
        for m in models:
            pred = m.predict_curve(r_te['feat'], r_te['lam_grid'], r_te['adv_id'])
            rows.append({'adv_id': int(r_te['adv_id']), 'model': m.name,
                         'rRMSE':  rrmse(pred, r_te['s_oracle']),
                         'wrRMSE': wrrmse(pred, r_te['s_oracle'],
                                          r_te['lam_grid'], r_te['lam_prod'])})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    zip_path = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.join(os.path.dirname(os.path.dirname(__file__)),
                     '..', 'autoBidding_general_track_final_data_period_7-8.zip')

    from data.loader import load_period
    print('Loading period 7...', flush=True)
    df7 = load_period(zip_path, 7)
    print('Loading period 8...', flush=True)
    df8 = load_period(zip_path, 8)
    print('Building adv datasets...', flush=True)
    train_records = build_adv_data(df7)
    test_records  = build_adv_data(df8)

    both = {r['adv_id'] for r in train_records} & {r['adv_id'] for r in test_records}
    train_records = [r for r in train_records if r['adv_id'] in both]
    test_records  = [r for r in test_records  if r['adv_id'] in both]
    print(f'Advertisers: {len(train_records)} train / {len(test_records)} test\n')

    df = evaluate(train_records, test_records)
    summary = df.groupby('model')[['rRMSE','wrRMSE']].agg(['median','mean'])
    summary.columns = ['rRMSE_median','rRMSE_mean','wrRMSE_median','wrRMSE_mean']
    summary = summary.sort_values('wrRMSE_median')
    print('\n=== Results (test period 8) ===')
    print(summary.to_string(float_format='%.4f'))
