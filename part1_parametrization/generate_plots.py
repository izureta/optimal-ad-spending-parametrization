"""
Generate all analysis plots and save to ../plots/.
Run from spending_fn/ directory.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from data.loader import load_period, get_advertiser_day, infer_lambda
from sampling import sample_oracle, sample_type1, sample_type2
from models import PowerLaw, Hill, PiecewisePowerLaw, MonotoneSpline, GPMonotone, ALL_MODELS

# ── config ─────────────────────────────────────────────────────────────
ZIP     = os.path.join(os.path.dirname(__file__), '..', 'autoBidding_general_track_final_data_period_7-8.zip')
PLOTDIR = os.path.join(os.path.dirname(__file__), '..', 'plots')
os.makedirs(PLOTDIR, exist_ok=True)

MODEL_COLORS = {'power_law':'#4C72B0','hill':'#DD8452','piecewise_pl':'#55A868','mono_spline':'#C44E52','gp_mono':'#8172B2'}
MODEL_LABELS = {'power_law':'Power Law','hill':'Hill','piecewise_pl':'Piecewise PL','mono_spline':'Mono Spline','gp_mono':'GP (mono. proj.)'}

plt.rcParams.update({'figure.dpi':130,'font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.grid':True,'grid.alpha':0.3})

ADV_IDS = [0, 5, 10, 20, 30, 40]

# ── load data ───────────────────────────────────────────────────────────
print('Loading data…')
df = load_period(ZIP, 7)
print(f'  {df.shape[0]:,} rows loaded')

def get_adv(adv_id):
    adv = get_advertiser_day(df, float(adv_id), 7)
    mp, pv = adv['market_price'].values, adv['pvalue'].values
    lam_prod = infer_lambda(adv)
    return mp, pv, lam_prod

# ── PLOT 1: ground-truth curves ─────────────────────────────────────────
print('Plot 1: ground-truth curves…')
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle('Ground-Truth Spending Curves — AuctionNet Period 7', fontsize=14)
for ax, adv_id in zip(axes.flatten(), ADV_IDS):
    mp, pv, lam_prod = get_adv(adv_id)
    l2, s2 = sample_oracle(mp, pv, lam_prod, n_grid=300, auction='second')
    l1, s1 = sample_oracle(mp, pv, lam_prod, n_grid=300, auction='first')
    ax.plot(l2, s2, lw=2, label='2nd price (GSP)')
    ax.plot(l1, s1, lw=2, linestyle='--', label='1st price')
    ax.axvline(lam_prod, color='red', lw=1, linestyle=':', alpha=0.7,
               label=f'λ_prod={lam_prod:.0f}')
    ax.set_title(f'Advertiser {adv_id}  (N={len(mp):,})')
    ax.set_xlabel('λ (bid multiplier)'); ax.set_ylabel('S(λ)')
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'{PLOTDIR}/01_ground_truth_curves.png', bbox_inches='tight')
plt.close(); print('  saved 01')

# ── helper: fit all models and plot ────────────────────────────────────
def plot_fits(ax, lam_gt, s_gt, lam_tr, s_tr, lam_prod, title,
              train_color='green', train_label='train pts'):
    ax.plot(lam_gt, s_gt, 'k-', lw=2.5, label='Ground truth', zorder=5)
    for M in ALL_MODELS:
        m = M().fit(lam_tr, s_tr)
        rrmse = m.relative_rmse(lam_gt, s_gt)
        ax.plot(lam_gt, m.predict(lam_gt), '--', lw=1.6,
                color=MODEL_COLORS[m.name],
                label=f'{MODEL_LABELS[m.name]}  {rrmse:.3f}')
    ax.scatter(lam_tr, s_tr, s=25, color=train_color, zorder=6,
               alpha=0.7, label=f'{len(lam_tr)} {train_label}')
    ax.axvline(lam_prod, color='gray', lw=1, linestyle=':', alpha=0.5)
    ax.set_title(title); ax.set_xlabel('λ'); ax.set_ylabel('S(λ)')
    ax.legend(fontsize=7)

# ── PLOT 2: oracle fit (2nd + 1st) ─────────────────────────────────────
for auction, tag in [('second','2nd'), ('first','1st')]:
    print(f'Plot 2: oracle fit {tag}…')
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f'Oracle Fit — {tag}-price Auction', fontsize=14)
    for ax, adv_id in zip(axes.flatten(), ADV_IDS):
        mp, pv, lam_prod = get_adv(adv_id)
        lam_gt, s_gt = sample_oracle(mp, pv, lam_prod, n_grid=300, auction=auction)
        plot_fits(ax, lam_gt, s_gt, lam_gt, s_gt, lam_prod,
                  f'Adv {adv_id} — oracle', train_label='oracle pts')
    plt.tight_layout()
    plt.savefig(f'{PLOTDIR}/02_oracle_fit_{tag}.png', bbox_inches='tight')
    plt.close(); print(f'  saved 02_{tag}')

# ── PLOT 3: type1 sampling (2nd + 1st) ─────────────────────────────────
for auction, tag in [('second','2nd'), ('first','1st')]:
    print(f'Plot 3: type1 {tag}…')
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    fig.suptitle(f'Type 1 Sampling — {tag}-price — ±10% around λ_prod', fontsize=14)
    for row, adv_id in enumerate([0, 5, 20]):
        mp, pv, lam_prod = get_adv(adv_id)
        lam_gt, s_gt = sample_oracle(mp, pv, lam_prod, n_grid=300, auction=auction)
        for col, n_tr in enumerate([10, 30, 100]):
            lam_tr, s_tr = sample_type1(mp, pv, lam_prod, n_points=n_tr,
                                        width=0.1, auction=auction, seed=42)
            ax = axes[row][col]
            ax.axvspan(lam_prod*0.9, lam_prod*1.1, alpha=0.07, color='green')
            plot_fits(ax, lam_gt, s_gt, lam_tr, s_tr, lam_prod,
                      f'Adv {adv_id} | N_train={n_tr}')
    plt.tight_layout()
    plt.savefig(f'{PLOTDIR}/03_type1_{tag}.png', bbox_inches='tight')
    plt.close(); print(f'  saved 03_{tag}')

# ── PLOT 4: type2 sampling (2nd + 1st) ─────────────────────────────────
for auction, tag in [('second','2nd'), ('first','1st')]:
    print(f'Plot 4: type2 {tag}…')
    fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    fig.suptitle(f'Type 2 Sampling — {tag}-price — 10% exploration, x∈[0,2]', fontsize=14)
    for row, adv_id in enumerate([0, 5, 20]):
        mp, pv, lam_prod = get_adv(adv_id)
        lam_gt, s_gt  = sample_oracle(mp, pv, lam_prod, n_grid=300, auction=auction)
        lam_tr, s_tr  = sample_type2(mp, pv, lam_prod, n_buckets=20,
                                     explore_rate=0.1, auction=auction, seed=42)
        s_true_at_tr  = np.interp(lam_tr, lam_gt, s_gt)
        rel_noise     = np.abs(s_tr - s_true_at_tr) / (s_true_at_tr + 1e-9) * 100

        # left: fits
        plot_fits(axes[row][0], lam_gt, s_gt, lam_tr, s_tr, lam_prod,
                  f'Adv {adv_id} — fits on Type 2 pts',
                  train_color='purple', train_label='Type2 obs')

        # right: noise per bucket
        ax = axes[row][1]
        ax.bar(range(len(lam_tr)), rel_noise, color='purple', alpha=0.6, edgecolor='white')
        ax.axhline(5, color='red', lw=1.2, linestyle='--', label='5% threshold')
        ax.set_xticks(range(len(lam_tr)))
        ax.set_xticklabels([f'{l:.0f}' for l in lam_tr], rotation=45, ha='right', fontsize=7)
        ax.set_xlabel('λ (bucket midpoint)'); ax.set_ylabel('Relative error (%)')
        ax.set_title(f'Adv {adv_id} — estimation noise per bucket')
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(f'{PLOTDIR}/04_type2_{tag}.png', bbox_inches='tight')
    plt.close(); print(f'  saved 04_{tag}')

print('\nAll plots saved to', PLOTDIR)
