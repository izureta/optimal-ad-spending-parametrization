"""Extract feature vectors from raw advertiser auction data."""

import numpy as np
import pandas as pd


FEATURE_COLS = [
    'mp_mean', 'mp_std', 'mp_p10', 'mp_p50', 'mp_p90',
    'pv_mean', 'pv_std', 'pv_p10', 'pv_p50', 'pv_p90',
    'ratio_mean', 'ratio_p50', 'ratio_p90',
    'lam_prod_norm',   # lam_prod / mp_p50  — scale-invariant
]

# Hill targets we predict (all in log-space for MLP)
TARGET_COLS_HILL = ['log_K_norm', 'log_n', 'log_smax_norm']


def extract_features(mp: np.ndarray, pv: np.ndarray, lam_prod: float) -> dict:
    """Return a flat feature dict for one advertiser."""
    ratio = pv / (mp + 1e-9)
    mp_p50 = float(np.percentile(mp, 50))
    feat = {
        'mp_mean': float(mp.mean()),
        'mp_std':  float(mp.std()),
        'mp_p10':  float(np.percentile(mp, 10)),
        'mp_p50':  mp_p50,
        'mp_p90':  float(np.percentile(mp, 90)),
        'pv_mean': float(pv.mean()),
        'pv_std':  float(pv.std()),
        'pv_p10':  float(np.percentile(pv, 10)),
        'pv_p50':  float(np.percentile(pv, 50)),
        'pv_p90':  float(np.percentile(pv, 90)),
        'ratio_mean': float(ratio.mean()),
        'ratio_p50':  float(np.percentile(ratio, 50)),
        'ratio_p90':  float(np.percentile(ratio, 90)),
        'lam_prod_norm': lam_prod / (mp_p50 + 1e-9),
    }
    return feat


def build_dataset(df_period, infer_lambda_fn, sample_oracle_fn,
                  hill_cls, adv_ids=None, n_grid=300, auction='second'):
    """
    Build (features X, targets y) arrays for all valid advertisers in df_period.

    Returns
    -------
    records : list of dicts with keys adv_id, features dict, hill params
    """
    from data.loader import get_advertiser_day

    if adv_ids is None:
        adv_ids = sorted(df_period['advertiser'].unique())

    records = []
    for adv_id in adv_ids:
        try:
            adv = get_advertiser_day(df_period, float(adv_id),
                                     int(df_period['period'].iloc[0]))
            mp  = adv['market_price'].values
            pv  = adv['pvalue'].values
            lp  = infer_lambda_fn(adv)
            if lp <= 0:
                continue

            feat = extract_features(mp, pv, lp)

            lam_gt, s_gt = sample_oracle_fn(mp, pv, lp, n_grid=n_grid, auction=auction)
            h = hill_cls().fit(lam_gt, s_gt)

            # scale-invariant targets in log-space
            smax_norm = h.s_max / (len(mp) * lp * pv.mean() + 1e-9)

            records.append({
                'adv_id':    adv_id,
                'lam_prod':  lp,
                'features':  feat,
                # raw Hill params (for reference)
                'hill_K':    h.K,
                'hill_n':    h.n,
                'hill_smax': h.s_max,
                # log-space targets for MLP
                'log_K_norm':   np.log(h.K / lp + 1e-9),
                'log_n':        np.log(h.n + 1e-9),
                'log_smax_norm': np.log(smax_norm + 1e-9),
            })
        except Exception:
            pass

    return records
