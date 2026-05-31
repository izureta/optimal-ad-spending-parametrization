"""
Detailed tuning and analysis of GP-based meta-predictors.

Investigates two GP applications:
  1. GPMeta-anchor: CatBoost predicts anchor S-values, GP interpolates.
     Tunes: number of anchors, GP kernel, length-scale.
  2. GPDirect: GP regression on (adv_id, features, λ) → S.
     Tunes: kernel, noise floor, length-scale floor.

Outputs aggregated wrRMSE/rRMSE tables to stdout and CSV.
"""

import os, sys
import warnings; warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF, Matern, WhiteKernel, ConstantKernel as C, RationalQuadratic,
)
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression

from data.loader import load_period
from compare import (
    build_adv_data, FEAT_COLS, _CBMultiOutput, _ohe_adv,
    rrmse, wrrmse,
)
import catboost as cb


# ─────────────────────────────────────────────────────────────────────────────
# Configurable GPMeta-anchor for tuning
# ─────────────────────────────────────────────────────────────────────────────

class GPMetaTuned:
    def __init__(self, n_anchors=12, kernel='rbf', length_scale=0.3,
                 noise=1e-4, anchor_max=2.5):
        self.n_anchors = n_anchors
        self.kernel_name = kernel
        self.length_scale = length_scale
        self.noise = noise
        self.anchor_max = anchor_max
        self._anchors_norm = np.linspace(0.1, anchor_max, n_anchors)

    @staticmethod
    def _s_scale(feat):
        return float(
            feat[FEAT_COLS.index('n_impr')]
            * feat[FEAT_COLS.index('ratio_p50')]
            * feat[FEAT_COLS.index('pv_mean')] + 1e-9
        )

    def _encode_targets(self, r):
        feat = r['feat']
        lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        anchors_lam = self._anchors_norm * lam_scale
        s_anchor = np.interp(anchors_lam, r['lam_grid'], r['s_oracle'])
        return np.log(s_anchor / self._s_scale(feat) + 1e-6)

    def _augment(self, adv_id, feat):
        return np.concatenate([[str(int(adv_id))], feat.astype(object)])

    def fit(self, train_records):
        Xs = [self._augment(r['adv_id'], r['feat']) for r in train_records]
        Y  = np.array([self._encode_targets(r) for r in train_records])
        X  = np.array(Xs, dtype=object)
        self._est = _CBMultiOutput(
            cat_features=[0],
            iterations=400, learning_rate=0.05, depth=5,
            loss_function='RMSE', verbose=0, random_seed=42,
        )
        self._est.fit(X, Y)
        return self

    def _build_kernel(self):
        if self.kernel_name == 'rbf':
            base = RBF(length_scale=self.length_scale,
                       length_scale_bounds='fixed')
        elif self.kernel_name == 'matern05':
            base = Matern(length_scale=self.length_scale,
                          length_scale_bounds='fixed', nu=0.5)
        elif self.kernel_name == 'matern15':
            base = Matern(length_scale=self.length_scale,
                          length_scale_bounds='fixed', nu=1.5)
        elif self.kernel_name == 'matern25':
            base = Matern(length_scale=self.length_scale,
                          length_scale_bounds='fixed', nu=2.5)
        elif self.kernel_name == 'rq':
            base = RationalQuadratic(length_scale=self.length_scale,
                                     alpha=1.0,
                                     length_scale_bounds='fixed',
                                     alpha_bounds='fixed')
        else:
            raise ValueError(self.kernel_name)
        return (C(1.0, 'fixed') * base
                + WhiteKernel(noise_level=self.noise,
                              noise_level_bounds='fixed'))

    def predict_curve(self, feat, lam_grid, adv_id):
        x_aug = np.array([self._augment(adv_id, feat)], dtype=object)
        log_s_norm = self._est.predict(x_aug)[0]
        s_anchors = np.maximum(
            (np.exp(log_s_norm) - 1e-6) * self._s_scale(feat), 0.0,
        )
        kernel = self._build_kernel()
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                      alpha=1e-6)
        X_anchor = self._anchors_norm.reshape(-1, 1)
        gp.fit(X_anchor, s_anchors)
        lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        s_pred = np.maximum(gp.predict((lam_grid / lam_scale).reshape(-1, 1)),
                            0.0)
        order = np.argsort(lam_grid)
        x_aug = np.concatenate([[0.0], lam_grid[order]])
        y_aug = np.concatenate([[0.0], s_pred[order]])
        iso = IsotonicRegression(y_min=0.0, increasing=True,
                                 out_of_bounds='clip')
        y_mono = iso.fit_transform(x_aug, y_aug)[1:]
        out = np.empty_like(s_pred); out[order] = y_mono
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Configurable GPDirect for tuning
# ─────────────────────────────────────────────────────────────────────────────

class GPDirectTuned:
    def __init__(self, n_lam_train=20, kernel='matern25',
                 ls_lower=0.3, ls_upper=30.0, ls_init=2.0,
                 noise_lower=1e-4, noise_upper=1.0, noise_init=0.05):
        self.n_lam_train = n_lam_train
        self.kernel_name = kernel
        self.ls_lower, self.ls_upper, self.ls_init = ls_lower, ls_upper, ls_init
        self.noise_lower = noise_lower
        self.noise_upper = noise_upper
        self.noise_init  = noise_init

    def _encode(self, adv_id, feat, lam):
        n = len(lam)
        lam_scale = feat[FEAT_COLS.index('ratio_p50')] + 1e-9
        n_scale = feat[FEAT_COLS.index('n_impr')] * lam_scale * \
                  feat[FEAT_COLS.index('pv_mean')] + 1e-9
        ohe = _ohe_adv(adv_id, self._train_advs)
        cols = np.column_stack([
            np.tile(ohe, (n, 1)),
            np.tile(feat, (n, 1)),
            lam / lam_scale,
        ])
        return cols, n_scale

    def fit(self, train_records):
        self._train_advs = sorted({r['adv_id'] for r in train_records})
        X_rows, y_rows = [], []
        for r in train_records:
            idx = np.linspace(0, len(r['lam_grid']) - 1,
                              self.n_lam_train).astype(int)
            lam = r['lam_grid'][idx]
            s   = r['s_oracle'][idx]
            X, ns = self._encode(r['adv_id'], r['feat'], lam)
            X_rows.append(X)
            y_rows.append(np.log(s / ns + 1e-6))
        X = np.vstack(X_rows); y = np.concatenate(y_rows)
        self._scaler = StandardScaler().fit(X)
        Xs = self._scaler.transform(X)
        if self.kernel_name == 'rbf':
            base = RBF(length_scale=self.ls_init,
                       length_scale_bounds=(self.ls_lower, self.ls_upper))
        elif self.kernel_name == 'matern25':
            base = Matern(length_scale=self.ls_init, nu=2.5,
                          length_scale_bounds=(self.ls_lower, self.ls_upper))
        elif self.kernel_name == 'matern15':
            base = Matern(length_scale=self.ls_init, nu=1.5,
                          length_scale_bounds=(self.ls_lower, self.ls_upper))
        else:
            raise ValueError(self.kernel_name)
        kernel = (C(1.0, (1e-2, 1e2)) * base
                  + WhiteKernel(noise_level=self.noise_init,
                                noise_level_bounds=(self.noise_lower,
                                                    self.noise_upper)))
        self._gp = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=2,
            normalize_y=True, alpha=1e-8, random_state=42,
        )
        self._gp.fit(Xs, y)
        self._fitted_kernel = str(self._gp.kernel_)
        return self

    def predict_curve(self, feat, lam_grid, adv_id):
        X, ns = self._encode(adv_id, feat, lam_grid)
        Xs = self._scaler.transform(X)
        s_pred = np.maximum((np.exp(self._gp.predict(Xs)) - 1e-6) * ns, 0.0)
        order = np.argsort(lam_grid)
        iso = IsotonicRegression(y_min=0.0, increasing=True,
                                 out_of_bounds='clip')
        s_mono = iso.fit_transform(lam_grid[order], s_pred[order])
        out = np.empty_like(s_pred); out[order] = s_mono
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Evaluate one model on all test records
# ─────────────────────────────────────────────────────────────────────────────

def eval_model(model, train_records, test_records):
    model.fit(train_records)
    by_adv = {r['adv_id']: r for r in test_records}
    rs, ws = [], []
    for r_tr in train_records:
        r_te = by_adv.get(r_tr['adv_id'])
        if r_te is None: continue
        pred = model.predict_curve(r_te['feat'], r_te['lam_grid'],
                                   r_te['adv_id'])
        rs.append(rrmse(pred, r_te['s_oracle']))
        ws.append(wrrmse(pred, r_te['s_oracle'], r_te['lam_grid'],
                         r_te['lam_prod']))
    return np.median(rs), np.median(ws)


# ─────────────────────────────────────────────────────────────────────────────
# Sweeps
# ─────────────────────────────────────────────────────────────────────────────

def sweep_gpmeta_anchor(train, test):
    """Sweep GPMeta-anchor kernel × n_anchors × length-scale."""
    rows = []
    for kernel in ['rbf', 'matern15', 'matern25', 'matern05', 'rq']:
        for n_anchors in [6, 8, 12, 16, 20]:
            for ls in [0.15, 0.30, 0.50]:
                m = GPMetaTuned(n_anchors=n_anchors, kernel=kernel,
                                length_scale=ls)
                rR, wR = eval_model(m, train, test)
                rows.append({
                    'model': 'GPMeta-anchor', 'kernel': kernel,
                    'n_anchors': n_anchors, 'length_scale': ls,
                    'rRMSE_med': rR, 'wrRMSE_med': wR,
                })
                print(f'  [GPMeta-anchor] kernel={kernel:8s} n={n_anchors:2d} '
                      f'ls={ls:.2f}  rRMSE={rR:.4f}  wrRMSE={wR:.4f}',
                      flush=True)
    return pd.DataFrame(rows)


def sweep_gpdirect(train, test):
    """Sweep GPDirect kernel × length-scale floor × noise floor."""
    rows = []
    for kernel in ['rbf', 'matern15', 'matern25']:
        for ls_lower in [0.3, 1.0, 3.0, 10.0]:
            for noise_lower in [1e-4, 1e-2, 0.1]:
                m = GPDirectTuned(kernel=kernel, ls_lower=ls_lower,
                                  ls_upper=50.0, ls_init=max(ls_lower, 2.0),
                                  noise_lower=noise_lower, noise_upper=1.0,
                                  noise_init=max(noise_lower, 0.05))
                rR, wR = eval_model(m, train, test)
                rows.append({
                    'model': 'GPDirect', 'kernel': kernel,
                    'ls_lower': ls_lower, 'noise_lower': noise_lower,
                    'fitted_kernel': m._fitted_kernel,
                    'rRMSE_med': rR, 'wrRMSE_med': wR,
                })
                print(f'  [GPDirect] kernel={kernel:8s} ls>={ls_lower:4.1f} '
                      f'noise>={noise_lower:.0e}  rRMSE={rR:.4f}  wrRMSE={wR:.4f}',
                      flush=True)
                print(f'         fitted: {m._fitted_kernel}', flush=True)
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Entry
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    zip_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            '..', 'autoBidding_general_track_final_data_period_7-8.zip')
    print('Loading data...', flush=True)
    df7 = load_period(zip_path, 7)
    df8 = load_period(zip_path, 8)
    train = build_adv_data(df7)
    test  = build_adv_data(df8)
    both = {r['adv_id'] for r in train} & {r['adv_id'] for r in test}
    train = [r for r in train if r['adv_id'] in both]
    test  = [r for r in test  if r['adv_id'] in both]
    print(f'Advertisers: {len(train)}\n', flush=True)

    print('=== Sweep 1: GPMeta-anchor (CatBoost base) ===', flush=True)
    df_anchor = sweep_gpmeta_anchor(train, test)

    print('\n=== Sweep 2: GPDirect (raw GP on 53-d input) ===', flush=True)
    df_direct = sweep_gpdirect(train, test)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                           '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    df_anchor.to_csv(os.path.join(out_dir, 'gp_tuning_anchor.csv'), index=False)
    df_direct.to_csv(os.path.join(out_dir, 'gp_tuning_direct.csv'), index=False)

    print('\n=== GPMeta-anchor top 10 ===')
    print(df_anchor.sort_values('wrRMSE_med').head(10).to_string(
        float_format='%.4f'))
    print('\n=== GPDirect top 10 ===')
    print(df_direct.sort_values('wrRMSE_med').head(10).to_string(
        float_format='%.4f'))

    print('\nResults saved to ../results/gp_tuning_*.csv')
