"""
Diagnostic: why does the meta-learner fail to predict Hill params?

Steps:
1. Build train/test records from periods 7/8
2. Check meta-learner R² on TRAINING data (if bad, features don't predict K at all)
3. Show feature–target correlations
4. Try fitting Hill params directly without log-space normalization
5. Compare wrRMSE curves
"""

import sys, os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
import warnings; warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from meta.compare import (
    build_adv_data, FEAT_COLS, _hill_encode, _hill_decode,
    rrmse, wrrmse, HillMeta, CatBoostDirect,
)
from models.hill import _hill

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'autoBidding_general_track_final_data_period_7-8.zip')


def load_records(zip_path):
    from data.loader import load_period
    print("Loading period 7...", flush=True)
    df7 = load_period(zip_path, 7)
    print("Loading period 8...", flush=True)
    df8 = load_period(zip_path, 8)
    print("Building adv data...", flush=True)
    tr = build_adv_data(df7)
    te = build_adv_data(df8)
    # keep only advertisers present in both
    tr_ids = {r['adv_id'] for r in tr}
    te_ids = {r['adv_id'] for r in te}
    both = tr_ids & te_ids
    tr = [r for r in tr if r['adv_id'] in both]
    te = [r for r in te if r['adv_id'] in both]
    print(f"  {len(tr)} train / {len(te)} test advertisers")
    return tr, te


def check_meta_r2(train_records):
    """Check how well Ridge predicts Hill params on training data itself."""
    Xs, Ys_log, Ys_raw = [], [], []
    for r in train_records:
        y_log = _hill_encode(r['feat'], r['hill_K'], r['hill_n'], r['hill_smax'])
        if y_log is None:
            continue
        Xs.append(r['feat'])
        Ys_log.append(y_log)
        Ys_raw.append([r['hill_K'], r['hill_n'], r['hill_smax']])

    X = np.array(Xs)
    Y_log = np.array(Ys_log)
    Y_raw = np.array(Ys_raw)

    pipe = Pipeline([('sc', StandardScaler()), ('r', Ridge(alpha=1.0))])
    mor_log = MultiOutputRegressor(pipe)
    mor_log.fit(X, Y_log)
    pred_log = mor_log.predict(X)

    print("\n=== Meta-learner R² on TRAINING data (log-encoded) ===")
    names = ['log_K_norm', 'log_n', 'log_smax_norm']
    for i, name in enumerate(names):
        r2 = r2_score(Y_log[:, i], pred_log[:, i])
        print(f"  {name:20s}: R²={r2:.4f}")

    # Decode and check K in original space
    K_true  = Y_raw[:, 0]
    K_preds = np.array([_hill_decode(pred_log[i], X[i])[0] for i in range(len(X))])
    print(f"\n  K true  range: {K_true.min():.1f} – {K_true.max():.1f}")
    print(f"  K pred  range: {K_preds.min():.1f} – {K_preds.max():.1f}")
    print(f"  R²(K raw): {r2_score(K_true, K_preds):.4f}")

    return X, Y_log, Y_raw


def feature_corr(X, Y_raw):
    """Pearson correlation of each feature with log(K), log(n), log(Smax)."""
    print("\n=== Pearson corr: features vs log(K), log(n), log(Smax) ===")
    Y_log_raw = np.log(Y_raw + 1e-9)
    for ti, tname in enumerate(['log_K', 'log_n', 'log_Smax']):
        corrs = [
            np.corrcoef(X[:, fi], Y_log_raw[:, ti])[0, 1]
            for fi in range(X.shape[1])
        ]
        top3 = np.argsort(np.abs(corrs))[::-1][:3]
        print(f"  {tname}: top-3 features = " +
              ', '.join(f'{FEAT_COLS[i]}({corrs[i]:+.3f})' for i in top3))


def try_direct_fit(train_records, test_records):
    """
    Train meta-learner directly on raw Hill params (no log-space normalization).
    Use Ridge on [K, n, log(Smax)] — simpler target space.
    """
    te_by_id = {r['adv_id']: r for r in test_records}

    Xs, Ys = [], []
    for r in train_records:
        if np.any(np.isnan([r['hill_K'], r['hill_n'], r['hill_smax']])):
            continue
        Xs.append(r['feat'])
        # Predict normalized K (K/mp_p50), n, log(Smax/n_scale)
        mp_p50   = r['feat'][FEAT_COLS.index('mp_p50')] + 1e-9
        n_scale  = r['feat'][FEAT_COLS.index('n_impr')] * mp_p50 + 1e-9
        Ys.append([
            r['hill_K'] / mp_p50,          # K_norm (linear, not log)
            r['hill_n'],                   # n (linear)
            np.log(r['hill_smax'] / n_scale + 1e-9),  # log Smax_norm
        ])

    X = np.array(Xs)
    Y = np.array(Ys)

    pipe = Pipeline([('sc', StandardScaler()), ('r', Ridge(alpha=1.0))])
    mor = MultiOutputRegressor(pipe)
    mor.fit(X, Y)

    pred_train = mor.predict(X)
    print("\n=== Direct-norm R² on TRAINING data ===")
    names = ['K_norm (linear)', 'n (linear)', 'log_Smax_norm']
    for i, name in enumerate(names):
        r2 = r2_score(Y[:, i], pred_train[:, i])
        print(f"  {name:25s}: R²={r2:.4f}  "
              f"true=[{Y[:,i].min():.2f},{Y[:,i].max():.2f}]  "
              f"pred=[{pred_train[:,i].min():.2f},{pred_train[:,i].max():.2f}]")

    # Evaluate on test
    wrs = []
    for r_tr in train_records:
        r_te = te_by_id.get(r_tr['adv_id'])
        if r_te is None:
            continue
        pred = mor.predict(r_tr['feat'].reshape(1, -1))[0]
        mp_p50  = r_te['feat'][FEAT_COLS.index('mp_p50')] + 1e-9
        n_scale = r_te['feat'][FEAT_COLS.index('n_impr')] * mp_p50 + 1e-9
        K    = float(np.clip(pred[0] * mp_p50, 1e-4, mp_p50 * 500))
        n    = float(np.clip(pred[1], 0.2, 25.0))
        smax = float(np.clip(np.exp(pred[2]) * n_scale, 1e-4, 1e12))
        curve = np.maximum(_hill(r_te['lam_grid'], smax, K, n), 0.0)
        wr = wrrmse(curve, r_te['s_oracle'], r_te['lam_grid'], r_te['lam_prod'])
        wrs.append(wr)

    print(f"\n  Direct-norm meta-learner  wrRMSE test: "
          f"median={np.median(wrs):.4f}  mean={np.mean(wrs):.4f}")
    return np.array(wrs)


def run_baseline_comparison(train_records, test_records):
    """Run all models and print median wrRMSE for comparison."""
    te_by_id = {r['adv_id']: r for r in test_records}

    models = {
        'hill_oracle':         [],
        'catboost_direct':     [],
        'hill_meta_ridge':     [],
        'hill_meta_catboost':  [],
    }

    cb_model = CatBoostDirect(n_lam_train=80, iterations=600)
    hm_ridge = HillMeta('ridge')
    hm_cb    = HillMeta('catboost')

    print("\nFitting models...")
    cb_model.fit(train_records);  print("  CatBoostDirect done")
    hm_ridge.fit(train_records);  print("  HillMeta(ridge) done")
    hm_cb.fit(train_records);     print("  HillMeta(catboost) done")

    for r_tr in train_records:
        r_te = te_by_id.get(r_tr['adv_id'])
        if r_te is None:
            continue

        oracle = np.maximum(
            _hill(r_te['lam_grid'], r_te['hill_smax'], r_te['hill_K'], r_te['hill_n']), 0.0
        )
        models['hill_oracle'].append(
            wrrmse(oracle, r_te['s_oracle'], r_te['lam_grid'], r_te['lam_prod'])
        )

        for key, model in [('catboost_direct', cb_model),
                           ('hill_meta_ridge', hm_ridge),
                           ('hill_meta_catboost', hm_cb)]:
            pred = model.predict_curve(r_te['feat'], r_te['lam_grid'])
            models[key].append(
                wrrmse(pred, r_te['s_oracle'], r_te['lam_grid'], r_te['lam_prod'])
            )

    print("\n=== wrRMSE comparison (test period 8) ===")
    print(f"  {'model':<25} {'median':>8}  {'mean':>8}  {'max':>8}")
    for name, vals in models.items():
        v = np.array(vals)
        print(f"  {name:<25} {np.median(v):8.4f}  {np.mean(v):8.4f}  {np.max(v):8.4f}")


if __name__ == '__main__':
    tr, te = load_records(DATA_PATH)

    X, Y_log, Y_raw = check_meta_r2(tr)
    feature_corr(X, Y_raw)
    try_direct_fit(tr, te)
    run_baseline_comparison(tr, te)
