"""Clean 'smoothness' figure: one real context, direct fit.
Shows that gradient boosting approximates cost(alpha) with a STEP function
(discontinuous derivative) while a structural form is SMOOTH — the property
that stabilises BiCB's gradient descent. Both track the true points."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import lightgbm as lgb
from scipy.interpolate import PchipInterpolator

plt.rcParams.update({'font.size': 14, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'axes.grid': True, 'grid.alpha': 0.25})
NAVY='#102C68'; GREEN='#2E7D44'; RED='#B23A48'

df = pd.read_csv('data/bidding_period_5_train.csv')
# pick one context (advertiser, timestep) in BCB mode (qu=ql=0) with a clean curve
g = df[(df.qu == 0) & (df.ql == 0)]
key = (g.groupby(['advertiser_id', 'time_step_index']).size()
        .sort_values().index[-1])  # context with most alpha points
ctx = g[(g.advertiser_id == key[0]) & (g.time_step_index == key[1])].sort_values('alpha')
a = ctx['alpha'].to_numpy(); cost = ctx['pcost_sum'].to_numpy()
la = np.log10(np.maximum(a, 1e-6)); y = np.log(cost + 1.0)
mask = (la > la.min()) & (la < la.max())  # interior
grid = np.linspace(la.min(), la.max(), 400)

# LightGBM fit on this context (alpha as feature) -> step function
m = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.2, max_depth=4,
                      min_child_samples=1, num_leaves=15, verbosity=-1)
m.fit(la.reshape(-1, 1), y)
y_lgb = m.predict(grid.reshape(-1, 1))
# smooth structural fit (monotone PCHIP through points)
yy = np.maximum.accumulate(y)  # enforce monotone
sp = PchipInterpolator(la, yy)
y_sm = sp(grid)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True,
                               gridspec_kw={'height_ratios': [2.1, 1]})
ax1.scatter(la, y, s=45, color='k', zorder=6, label='истинные точки cost(α)')
ax1.plot(grid, y_lgb, color=RED, lw=2.4, label='Градиентный бустинг — ступенчатый')
ax1.plot(grid, y_sm, color=GREEN, lw=2.6, label='Структурная форма — гладкая')
ax1.set_ylabel('log(cost + 1)')
ax1.set_title('Аппроксимация cost(α) для одного контекста', fontweight='bold', color=NAVY)
ax1.legend(frameon=False, fontsize=12, loc='upper left')

# derivative (finite difference) — the actual mechanism
d_lgb = np.gradient(y_lgb, grid); d_sm = np.gradient(y_sm, grid)
ax2.plot(grid, d_lgb, color=RED, lw=2.2, label='производная бустинга')
ax2.plot(grid, d_sm, color=GREEN, lw=2.4, label='производная структурной формы')
ax2.set_ylabel('∂cost / ∂α'); ax2.set_xlabel('log₁₀(α) — мультипликатор ставки')
ax2.set_title('Производная: бустинг скачет, структурная форма — устойчива',
              fontsize=13, color=NAVY)
ax2.legend(frameon=False, fontsize=11, loc='upper right')
plt.tight_layout(); plt.savefig('/tmp/deck/assets/smooth_vs_step.png', bbox_inches='tight'); plt.close()
print('smooth_vs_step ok; context adv', key[0], 'ts', key[1], 'pts', len(a))
