"""Clean fit-overlay figures: real S(lambda) + parameterisation approximations."""
import os, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.loader import load_period, get_advertiser_day, infer_lambda
from sampling import sample_oracle, sample_type1, sample_type2
from models import ALL_MODELS

plt.rcParams.update({'font.size': 15, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'axes.grid': True, 'grid.alpha': 0.25})
RU = {'power_law':'Степенная','hill':'Хилла','piecewise_pl':'Кусочная','mono_spline':'Сплайн','gp_mono':'GP'}
COL = {'power_law':'#8C8C8C','hill':'#DD8452','piecewise_pl':'#9A8AC4','mono_spline':'#2456A6','gp_mono':'#2E7D44'}
OUT = '/tmp/deck/assets/'
ZIP = os.path.join(os.path.dirname(__file__), '..', 'autoBidding_general_track_final_data_period_7-8.zip')

print('loading...', flush=True)
df = load_period(ZIP, 7)
ADV = 5
adv = get_advertiser_day(df, float(ADV), 7)
mp, pv = adv['market_price'].values, adv['pvalue'].values
lp = infer_lambda(adv)
lam_gt, s_gt = sample_oracle(mp, pv, lp, n_grid=300, auction='second')
scale = 1e3  # show in thousands

def fmt(ax):
    ax.set_xlabel('λ — средняя ставка (мультипликатор)')
    ax.set_ylabel('S(λ) — суточные траты, тыс.')
    ax.axvline(lp, color='gray', lw=1, ls=':', alpha=0.7)
    ax.legend(frameon=False, fontsize=13, loc='upper left')

# ── 1A. DENSE FIT: how well each form fits the true curve ────────────
fig, ax = plt.subplots(figsize=(8.4, 5.0))
ax.plot(lam_gt, s_gt/scale, '-', color='0.15', lw=4.5, alpha=0.85, label='Истинная S(λ)', zorder=3)
for M in ALL_MODELS:
    m = M().fit(lam_gt, s_gt)
    ax.plot(lam_gt, m.predict(lam_gt)/scale, '--', lw=2.2, color=COL[m.name], label=RU[m.name], zorder=5)
fmt(ax)
ax.set_title('Аппроксимация реальной кривой трат (плотные данные)', fontweight='bold', color='#102C68')
ax.text(lp, ax.get_ylim()[1]*0.02, '  λ_prod', color='gray', fontsize=11)
plt.tight_layout(); plt.savefig(OUT+'fit_dense.png', bbox_inches='tight'); plt.close()
print('fit_dense', flush=True)

# ── 1B. LIMITED DATA (cluster ±10%): extrapolation behaviour ─────────
lam_tr, s_tr = sample_type1(mp, pv, lp, n_points=20, width=0.1, auction='second', seed=42)
fig, ax = plt.subplots(figsize=(8.4, 5.0))
ax.axvspan(lp*0.9, lp*1.1, color='#2E7D44', alpha=0.08, label='обучающая зона ±10%')
ax.plot(lam_gt, s_gt/scale, 'k-', lw=3, label='Истинная S(λ)', zorder=5)
for M in ALL_MODELS:
    m = M().fit(lam_tr, s_tr)
    ax.plot(lam_gt, m.predict(lam_gt)/scale, '--', lw=2, color=COL[m.name], label=RU[m.name])
ax.scatter(lam_tr, s_tr/scale, s=30, color='#102C68', zorder=6, alpha=0.8)
fmt(ax)
ax.set_ylim(-0.05*s_gt.max()/scale, 1.15*s_gt.max()/scale)
ax.set_title('Экстраполяция по узкому кластеру наблюдений', fontweight='bold', color='#102C68')
plt.tight_layout(); plt.savefig(OUT+'fit_cluster.png', bbox_inches='tight'); plt.close()
print('fit_cluster', flush=True)
print('DONE', flush=True)
