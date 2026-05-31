"""Presentation-ready figures for the BiCB Time-Machine comparison.

Reads results/offline.csv and results/downstream_*_3adv.csv, produces:
  plots/fig_offline_mse.png        — offline accuracy bar (all candidates)
  plots/fig_downstream_revenue.png — downstream revenue bar (all candidates)
  plots/fig_mse_vs_revenue.png     — the inversion scatter (accuracy vs revenue)
  plots/fig_cost_curves.png        — cost(alpha): smooth (ours) vs step (GB)
Run after eval_offline.py + the downstream runs.
"""
import warnings; warnings.filterwarnings('ignore')
import os, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'figure.dpi': 140, 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False})
os.makedirs('plots', exist_ok=True)

STRUCT = {'HillMeta', 'PowerLawMeta', 'PiecewisePLMeta', 'SplineMeta', 'GPMeta'}
def color(m): return '#55A868' if m in STRUCT else '#C44E52'


# ── 1. offline MSE bar ──────────────────────────────────────────────────────
off = pd.read_csv('results/offline.csv')
off = off[~off.model.str.contains('OOD')].sort_values('MSE')
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(off.model, off.MSE, color=[color(m) for m in off.model])
ax.set_xlabel('Offline MSE на period 5 (ниже = точнее)')
ax.set_title('Offline-точность Time Machine (обучены на ОДНИХ данных)')
ax.invert_yaxis()
for i, v in enumerate(off.MSE):
    ax.text(v, i, f' {v:.3f}', va='center', fontsize=9)
plt.tight_layout(); plt.savefig('plots/fig_offline_mse.png', bbox_inches='tight'); plt.close()
print('saved plots/fig_offline_mse.png')


# ── 2 & 3. downstream revenue (if available) ────────────────────────────────
# Models excluded from the final thesis comparison (kept: LightGBM + 3 structural)
EXCLUDE = {'CatBoost', 'PowerLawMeta', 'PiecewisePLMeta'}
dfs = []
for f in glob.glob('results/downstream_*_3adv.csv'):
    if 'summary' in f:
        continue
    d = pd.read_csv(f)
    if 'reward' not in d.columns or d.model.iloc[0] in EXCLUDE:
        continue
    dfs.append(d)
if dfs:
    dd = pd.concat(dfs, ignore_index=True)
    agg = dd.groupby('model').agg(reward=('reward', 'sum'),
                                  click=('click', 'sum')).reset_index()
    agg = agg.sort_values('reward', ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(agg.model, agg.reward, color=[color(m) for m in agg.model])
    ax.set_xlabel('Суммарная ценность кампании (конверсии), 3 рекламодателя')
    ax.set_title('Downstream BiCB Algorithm 1: выручка (выше = лучше)')
    ax.invert_yaxis()
    for i, v in enumerate(agg.reward):
        ax.text(v, i, f' {v:.0f}', va='center', fontsize=9)
    plt.tight_layout(); plt.savefig('plots/fig_downstream_revenue.png', bbox_inches='tight'); plt.close()
    print('saved plots/fig_downstream_revenue.png')

    # inversion scatter: offline MSE (x) vs downstream revenue (y)
    m = off.merge(agg, on='model', how='inner')
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, r in m.iterrows():
        ax.scatter(r.MSE, r.reward, s=120, color=color(r.model),
                   edgecolor='k', zorder=3)
        ax.annotate(r.model, (r.MSE, r.reward), fontsize=9,
                    xytext=(5, 5), textcoords='offset points')
    ax.set_xlabel('Offline MSE (точечная точность)')
    ax.set_ylabel('Downstream выручка (конверсии)')
    ax.set_title('Точность ≠ downstream-качество:\nгладкие структурные модели (зелёные) выигрывают')
    plt.tight_layout(); plt.savefig('plots/fig_mse_vs_revenue.png', bbox_inches='tight'); plt.close()
    print('saved plots/fig_mse_vs_revenue.png')


# ── 4. cost(alpha) illustration: smooth vs step ─────────────────────────────
import joblib
val = pd.read_csv('data/bidding_period_5_train.csv')
# pick one representative context (advertiser 0, mid time-step, qu=ql=0)
ctx0 = val[(val.advertiser_id == val.advertiser_id.iloc[0]) & (val.qu == 0) & (val.ql == 0)]
ts0 = sorted(ctx0.time_step_index.unique())[len(ctx0.time_step_index.unique()) // 2]
ctx0 = ctx0[ctx0.time_step_index == ts0].sort_values('alpha')
alpha_grid = np.geomspace(max(ctx0.alpha.min(), 1e-3), ctx0.alpha.max(), 200)
base = ctx0.iloc[0]
def mk(a):
    return pd.DataFrame({'advertiser_id': base.advertiser_id, 'budget': base.budget,
                         'time_step_index': base.time_step_index,
                         'cpc_upper': base.cpc_upper, 'cpc_lower': base.cpc_lower,
                         'p': base.cpc_upper / np.maximum(a, 1e-8), 'qu': 0.0, 'ql': 0.0,
                         'alpha': a, 'beta': 0.0})
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.scatter(ctx0.alpha, np.log(ctx0.pcost_sum + 1), s=30, color='k', zorder=5,
           label='истинные точки')
for name, c, st in [('GPMeta', '#55A868', '-'), ('SplineMeta', '#4C72B0', '--'),
                    ('LightGBM', '#C44E52', '-')]:
    try:
        mdl = joblib.load(f'results/models/{name}.pkl')
        yp = mdl.predict(mk(alpha_grid))
        ax.plot(alpha_grid, yp, st, color=c, lw=2, label=name)
    except Exception as e:
        print('skip', name, e)
ax.set_xscale('log'); ax.set_xlabel('α (мультипликатор ставки)')
ax.set_ylabel('log(cost+1)')
ax.set_title('Форма предсказателя cost(α):\nнепрерывная (GP/Spline) vs ступенчатая (LightGBM)')
ax.legend()
plt.tight_layout(); plt.savefig('plots/fig_cost_curves.png', bbox_inches='tight'); plt.close()
print('saved plots/fig_cost_curves.png')
print('Done. Figures in plots/')
