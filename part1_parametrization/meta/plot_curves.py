"""
Visualize oracle S(λ) vs CatBoostDirect vs HillMeta(ridge) for test advertisers.

Saves spending_fn/meta/curves_comparison.png
"""

import sys, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings; warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data.loader import load_period
from meta.compare import (
    build_adv_data, evaluate,
    CatBoostDirect, HillMeta,
    wrrmse, rrmse, FEAT_COLS,
)
from models.hill import _hill

ZIP = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                   '..', 'autoBidding_general_track_final_data_period_7-8.zip')

COLORS = {
    'oracle':     ('#222222', '-',  2.2),
    'hill_oracle':('#2166ac', '--', 1.5),
    'catboost':   ('#d6604d', '-',  1.8),
    'hill_meta':  ('#4dac26', '-',  1.8),
}


def main():
    print('Loading data...', flush=True)
    df7 = load_period(ZIP, 7)
    df8 = load_period(ZIP, 8)
    tr = build_adv_data(df7)
    te = build_adv_data(df8)
    both = {r['adv_id'] for r in tr} & {r['adv_id'] for r in te}
    tr = [r for r in tr if r['adv_id'] in both]
    te = [r for r in te if r['adv_id'] in both]
    print(f'  {len(tr)} advertisers')

    print('Fitting models...', flush=True)
    cb_model = CatBoostDirect(n_lam_train=80, iterations=600)
    hm_model = HillMeta('ridge')
    cb_model.fit(tr);  print('  CatBoostDirect done')
    hm_model.fit(tr);  print('  HillMeta(ridge) done')

    te_by_id = {r['adv_id']: r for r in te}

    # Compute per-advertiser wrRMSE for both models to pick representative cases
    results = []
    for r_tr in tr:
        r_te = te_by_id.get(r_tr['adv_id'])
        if r_te is None:
            continue
        lam, s_true = r_te['lam_grid'], r_te['s_oracle']
        lam_prod = r_te['lam_prod']

        cb_pred  = cb_model.predict_curve(r_te['feat'], lam)
        hm_pred  = hm_model.predict_curve(r_te['feat'], lam)
        hor_pred = np.maximum(_hill(lam, r_te['hill_smax'], r_te['hill_K'], r_te['hill_n']), 0.0)

        results.append({
            'adv_id': int(r_te['adv_id']),
            'r_te': r_te,
            'cb_pred':  cb_pred,
            'hm_pred':  hm_pred,
            'hor_pred': hor_pred,
            'wr_cb': wrrmse(cb_pred,  s_true, lam, lam_prod),
            'wr_hm': wrrmse(hm_pred,  s_true, lam, lam_prod),
            'wr_or': wrrmse(hor_pred, s_true, lam, lam_prod),
        })

    results.sort(key=lambda x: x['wr_hm'])

    # Pick: 2 best HillMeta, 2 median, 2 worst
    n = len(results)
    indices = [0, 1, n//2 - 1, n//2, n-2, n-1]
    chosen  = [results[i] for i in indices]
    labels  = ['best', 'best', 'median', 'median', 'worst', 'worst']

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        'Spending curve S(λ): Oracle vs CatBoostDirect vs HillMeta (Ridge)\n'
        'Train: period 7 → Test: period 8',
        fontsize=13, fontweight='bold', y=0.98,
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.32)

    for idx, (row, case_label) in enumerate(zip(chosen, labels)):
        ax = fig.add_subplot(gs[idx // 3, idx % 3])
        r_te    = row['r_te']
        lam     = r_te['lam_grid']
        s_true  = r_te['s_oracle']
        lam_prod = r_te['lam_prod']

        # Shade the Gaussian weight region (σ = 0.3·λ_prod)
        sig = 0.3 * lam_prod
        ax.axvspan(lam_prod - 2*sig, lam_prod + 2*sig,
                   color='#f0f0f0', zorder=0, label='_nolegend_')

        ax.plot(lam, s_true,         color=COLORS['oracle'][0],
                ls=COLORS['oracle'][1],     lw=COLORS['oracle'][2],    label='Oracle S(λ)')
        ax.plot(lam, row['hor_pred'], color=COLORS['hill_oracle'][0],
                ls=COLORS['hill_oracle'][1], lw=COLORS['hill_oracle'][2], label='Hill oracle fit')
        ax.plot(lam, row['cb_pred'],  color=COLORS['catboost'][0],
                ls=COLORS['catboost'][1],   lw=COLORS['catboost'][2],   label='CatBoostDirect')
        ax.plot(lam, row['hm_pred'],  color=COLORS['hill_meta'][0],
                ls=COLORS['hill_meta'][1],  lw=COLORS['hill_meta'][2],  label='HillMeta (Ridge)')

        ax.axvline(lam_prod, color='#888888', lw=1.0, ls=':', label='λ_prod')

        adv = row['adv_id']
        ax.set_title(
            f'Adv {adv}  [{case_label}]\n'
            f'wrRMSE — CB: {row["wr_cb"]:.3f}  HM: {row["wr_hm"]:.3f}  '
            f'Oracle: {row["wr_or"]:.3f}',
            fontsize=8.5,
        )
        ax.set_xlabel('λ (bid multiplier)', fontsize=8)
        ax.set_ylabel('Spending S(λ)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f'{x/1000:.0f}k' if x >= 1000 else f'{x:.1f}')
        )

        if idx == 0:
            ax.legend(fontsize=7, loc='upper left')

    out = os.path.join(os.path.dirname(__file__), 'curves_comparison.png')
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print(f'\nSaved → {out}')
    plt.show()


if __name__ == '__main__':
    main()
