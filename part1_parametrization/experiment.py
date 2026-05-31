"""
Experiment: model comparison across sample sizes and sampling strategies.

Sweeps N_train ∈ {5, 10, 20, 50, 100, 200} for:
  - Type 1 sampling  (cluster ±10% around λ_prod)
  - Type 2 sampling  (n_buckets ≈ N/10 per-auction exploration)

Metrics aggregated over ADV_IDS × N_SEEDS per cell.

Also runs cross-period validation: train on period 7, test on period 8.

Saves:
  plots/05_sweep_type1.png
  plots/06_sweep_type2.png
  plots/07_cross_period.png
  results/sweep_results.csv
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

import builtins as _b
_orig_print = _b.print
def print(*args, **kwargs):
    kwargs.setdefault('flush', True)
    _orig_print(*args, **kwargs)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from data.loader  import load_period, get_advertiser_day, infer_lambda
from sampling     import sample_oracle, sample_type1, sample_type2
from models       import PowerLaw, Hill, PiecewisePowerLaw, MonotoneSpline, ALL_MODELS

# ── config ──────────────────────────────────────────────────────────────────
ZIP      = os.path.join(os.path.dirname(__file__), '..', 'autoBidding_general_track_final_data_period_7-8.zip')
PLOTDIR  = os.path.join(os.path.dirname(__file__), '..', 'plots')
RESDIR   = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(PLOTDIR, exist_ok=True)
os.makedirs(RESDIR,  exist_ok=True)

MODEL_COLORS = {'power_law':'#4C72B0', 'hill':'#DD8452',
                'piecewise_pl':'#55A868', 'mono_spline':'#C44E52',
                'gp_mono':'#8172B2'}
MODEL_LABELS = {'power_law':'Power Law', 'hill':'Hill',
                'piecewise_pl':'Piecewise PL (proposed)',
                'mono_spline':'Monotone Spline',
                'gp_mono':'GP (monotone projection)'}

ADV_IDS   = [0, 5, 10, 20, 30, 40]
N_SEEDS   = 5                               # random seeds per (adv, N) cell
N1_GRID   = [5, 10, 20, 50, 100, 200]       # type1: n_points
N2_GRID   = [5, 10, 15, 20, 30, 40]         # type2: n_buckets

plt.rcParams.update({'figure.dpi': 130, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3})


# ── helpers ──────────────────────────────────────────────────────────────────
def evaluate_models(lam_tr, s_tr, lam_gt, s_gt, lam_prod=None):
    """Fit all models on (lam_tr, s_tr), evaluate rRMSE and wrRMSE on ground-truth grid."""
    out = {}
    for M in ALL_MODELS:
        try:
            m = M().fit(lam_tr, s_tr)
            rrmse = m.relative_rmse(lam_gt, s_gt)
            out[m.name] = rrmse
            if lam_prod is not None:
                out[m.name + '_w'] = m.weighted_relative_rmse(lam_gt, s_gt, lam_prod)
        except Exception:
            out[M().name] = np.nan
            if lam_prod is not None:
                out[M().name + '_w'] = np.nan
    return out


def sweep_type1(df7, auction='second'):
    rows = []
    total = len(ADV_IDS) * len(N1_GRID) * N_SEEDS
    done  = 0
    t0    = time.time()
    for adv_id in ADV_IDS:
        adv  = get_advertiser_day(df7, float(adv_id), 7)
        mp   = adv['market_price'].values
        pv   = adv['pvalue'].values
        lp   = infer_lambda(adv)
        lam_gt, s_gt = sample_oracle(mp, pv, lp, n_grid=300, auction=auction)
        for n in N1_GRID:
            for seed in range(N_SEEDS):
                lam_tr, s_tr = sample_type1(mp, pv, lp, n_points=n,
                                            width=0.1, auction=auction, seed=seed)
                res = evaluate_models(lam_tr, s_tr, lam_gt, s_gt, lam_prod=lp)
                for model_name, val in res.items():
                    is_weighted = model_name.endswith('_w')
                    rows.append({'adv': adv_id, 'N': n, 'seed': seed,
                                 'model': model_name.removesuffix('_w'),
                                 'rRMSE': val, 'weighted': is_weighted,
                                 'sampling': 'type1', 'auction': auction})
                done += 1
                if done % 10 == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / done * (total - done)
                    print(f'  [type1 {auction}] {done}/{total}  elapsed={elapsed:.0f}s  ETA={eta:.0f}s')
    print(f'  type1 {auction}: done ({time.time()-t0:.1f}s)')
    return pd.DataFrame(rows)


def sweep_type2(df7, auction='second'):
    rows = []
    total = len(ADV_IDS) * len(N2_GRID) * N_SEEDS
    done  = 0
    t0    = time.time()
    for adv_id in ADV_IDS:
        adv  = get_advertiser_day(df7, float(adv_id), 7)
        mp   = adv['market_price'].values
        pv   = adv['pvalue'].values
        lp   = infer_lambda(adv)
        lam_gt, s_gt = sample_oracle(mp, pv, lp, n_grid=300, auction=auction)
        for n_b in N2_GRID:
            for seed in range(N_SEEDS):
                lam_tr, s_tr = sample_type2(mp, pv, lp, n_buckets=n_b,
                                            explore_rate=0.1, auction=auction,
                                            seed=seed)
                if len(lam_tr) < 2:
                    done += 1
                    continue
                res = evaluate_models(lam_tr, s_tr, lam_gt, s_gt, lam_prod=lp)
                for model_name, val in res.items():
                    is_weighted = model_name.endswith('_w')
                    rows.append({'adv': adv_id, 'N_buckets': n_b,
                                 'seed': seed, 'model': model_name.removesuffix('_w'),
                                 'rRMSE': val, 'weighted': is_weighted,
                                 'sampling': 'type2', 'auction': auction})
                done += 1
                if done % 10 == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / done * (total - done)
                    print(f'  [type2 {auction}] {done}/{total}  elapsed={elapsed:.0f}s  ETA={eta:.0f}s')
    print(f'  type2 {auction}: done ({time.time()-t0:.1f}s)')
    return pd.DataFrame(rows)


def cross_period(df7, df8, auction='second'):
    """Train on period-7 oracle, evaluate on period-8 ground truth.

    Evaluation range: [0, 2*lp7] — the training domain — so we test shape
    transfer without out-of-range extrapolation artefacts.
    """
    rows = []
    for adv_id in ADV_IDS:
        # period 7 — train
        adv7  = get_advertiser_day(df7, float(adv_id), 7)
        mp7, pv7 = adv7['market_price'].values, adv7['pvalue'].values
        lp7  = infer_lambda(adv7)
        lam_tr, s_tr = sample_oracle(mp7, pv7, lp7, n_grid=100, auction=auction)

        # period 8 — test; ground-truth on period-7 λ-range
        adv8  = get_advertiser_day(df8, float(adv_id), 8)
        mp8, pv8 = adv8['market_price'].values, adv8['pvalue'].values
        # evaluate on period-7 λ range so models aren't asked to extrapolate
        lam_gt8 = np.linspace(0, 2 * lp7, 300)
        s_gt8   = np.array([])
        from curves import spending_curve
        s_gt8 = spending_curve(mp8, pv8, lam_gt8, auction)

        res = evaluate_models(lam_tr, s_tr, lam_gt8, s_gt8, lam_prod=lp7)
        for model_name, val in res.items():
            is_weighted = model_name.endswith('_w')
            rows.append({'adv': adv_id, 'model': model_name.removesuffix('_w'),
                         'rRMSE': val, 'weighted': is_weighted,
                         'auction': auction})
        print(f'  cross-period {auction} adv {adv_id}  ' + '  '.join(f'{k}={v:.4f}' for k,v in res.items()))
    return pd.DataFrame(rows)


# ── PLOT helpers ──────────────────────────────────────────────────────────────
def plot_sweep(df_sweep, x_col, title, xlabel, fname):
    # 2 rows × 2 cols: (unweighted, weighted) × (2nd, 1st)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    q25 = lambda s: s.quantile(0.25)
    q75 = lambda s: s.quantile(0.75)
    for col, auction in enumerate(['second', 'first']):
        for row, weighted in enumerate([False, True]):
            ax = axes[row][col]
            sub = df_sweep[(df_sweep['auction'] == auction) &
                           (df_sweep['weighted'] == weighted)]
            agg = sub.groupby([x_col, 'model'])['rRMSE'].agg(
                median='median', q25=q25, q75=q75).reset_index()
            for M in ALL_MODELS:
                mn = M().name
                g  = agg[agg['model'] == mn].sort_values(x_col)
                ax.plot(g[x_col], g['median'], '-o', lw=2, ms=5,
                        color=MODEL_COLORS[mn], label=MODEL_LABELS[mn])
                ax.fill_between(g[x_col], g['q25'], g['q75'],
                                alpha=0.15, color=MODEL_COLORS[mn])
            price = '2nd' if auction == 'second' else '1st'
            metric = 'wrRMSE (λ_prod weighted)' if weighted else 'rRMSE (uniform)'
            ax.set_title(f'{price}-price — {metric}')
            ax.set_xlabel(xlabel)
            ax.set_ylabel(metric + '  (median ± IQR)')
            ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{PLOTDIR}/{fname}', bbox_inches='tight')
    plt.close()
    print(f'  saved {fname}')


def plot_cross_period(df_cp):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for col, auction in enumerate(['second', 'first']):
        for row, weighted in enumerate([False, True]):
            ax = axes[row][col]
            sub = df_cp[(df_cp['auction'] == auction) & (df_cp['weighted'] == weighted)]
            agg = sub.groupby('model')['rRMSE'].agg(['mean', 'std'])
            models = [M().name for M in ALL_MODELS]
            means  = [agg.loc[m, 'mean'] if m in agg.index else 0 for m in models]
            stds   = [agg.loc[m, 'std']  if m in agg.index else 0 for m in models]
            colors = [MODEL_COLORS[m] for m in models]
            labels = [MODEL_LABELS[m] for m in models]
            ax.bar(range(len(models)), means, yerr=stds, color=colors,
                   capsize=5, alpha=0.85)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(labels, rotation=15, ha='right', fontsize=8)
            price = '2nd' if auction == 'second' else '1st'
            metric = 'wrRMSE' if weighted else 'rRMSE'
            ax.set_ylabel(f'{metric} (period 8)')
            ax.set_title(f'{price}-price — {metric}')
    fig.suptitle('Cross-Period Validation — Train P7 → Test P8', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{PLOTDIR}/07_cross_period.png', bbox_inches='tight')
    plt.close()
    print('  saved 07_cross_period.png')


# ── main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    t_start = time.time()
    print('Loading period 7…')
    df7 = load_period(ZIP, 7)
    print(f'  {df7.shape[0]:,} rows  ({time.time()-t_start:.1f}s)')

    print('Loading period 8…')
    df8 = load_period(ZIP, 8)
    print(f'  {df8.shape[0]:,} rows  ({time.time()-t_start:.1f}s total)')

    all_rows = []

    # ── Type 1 sweep ─────────────────────────────────────────────────────────
    print('\n[1/3] Type 1 sweep…')
    df_t1 = pd.concat([sweep_type1(df7, a) for a in ['second', 'first']])
    all_rows.append(df_t1)
    plot_sweep(df_t1, 'N',
               'Type 1 Sampling — rRMSE vs N training points\n(±10% cluster, averaged over 6 advertisers × 5 seeds)',
               'N training points', '05_sweep_type1.png')

    # ── Type 2 sweep ─────────────────────────────────────────────────────────
    print('\n[2/3] Type 2 sweep…')
    df_t2 = pd.concat([sweep_type2(df7, a) for a in ['second', 'first']])
    all_rows.append(df_t2)
    plot_sweep(df_t2, 'N_buckets',
               'Type 2 Sampling — rRMSE vs Number of Buckets\n(10% exploration, averaged over 6 advertisers × 5 seeds)',
               'N exploration buckets', '06_sweep_type2.png')

    # ── Cross-period ─────────────────────────────────────────────────────────
    print('\n[3/3] Cross-period validation…')
    df_cp = pd.concat([cross_period(df7, df8, a) for a in ['second', 'first']])
    all_rows.append(df_cp)
    plot_cross_period(df_cp)

    # ── Save CSV ─────────────────────────────────────────────────────────────
    df_all = pd.concat(all_rows, ignore_index=True)
    csv_path = f'{RESDIR}/sweep_results.csv'
    df_all.to_csv(csv_path, index=False)
    print(f'\nResults saved to {csv_path}')

    # ── Print summary tables ──────────────────────────────────────────────────
    for sampling in ['type1', 'type2']:
        sub  = df_all[df_all['sampling'] == sampling]
        xcol = 'N' if sampling == 'type1' else 'N_buckets'
        if sub.empty:
            continue
        for weighted, label in [(False, 'rRMSE'), (True, 'wrRMSE')]:
            piv = (sub[sub['weighted'] == weighted]
                   .groupby([xcol, 'model'])['rRMSE'].mean().unstack())
            piv.columns = [MODEL_LABELS.get(c, c) for c in piv.columns]
            print(f'\n=== {sampling.upper()} — mean {label} (second+first, all advs) ===')
            print(piv.round(4).to_string())

    for weighted, label in [(False, 'rRMSE'), (True, 'wrRMSE')]:
        piv_cp = (df_cp[df_cp['weighted'] == weighted]
                  .groupby('model')['rRMSE'].agg(['mean', 'std']).round(4))
        piv_cp.index = [MODEL_LABELS.get(i, i) for i in piv_cp.index]
        print(f'\n=== CROSS-PERIOD — {label} ===')
        print(piv_cp.to_string())

    print('\nDone.')
