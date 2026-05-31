"""Fair offline comparison of ALL candidates on the SAME period-5 grid.

Every candidate was trained on identical data (train_all.py). Here we measure
pure predictive accuracy of log(cost+1) on period-5 (broad-alpha grid). The
published BiCB LightGBM is added only as an out-of-distribution reference.

Run:  python eval_offline.py
Output: results/offline.csv  + console table.
"""
import warnings; warnings.filterwarnings('ignore')
import os, joblib
import numpy as np, pandas as pd
import lightgbm as lgb
from spending_tm.models import ALL_CANDIDATES, DIRECT_FEATS

val = pd.read_csv('./data/bidding_period_5_train.csv')
y_true = np.log(val['pcost_sum'].to_numpy() + 1.0)

rows = []
for name in ALL_CANDIDATES:
    m = joblib.load(f'./results/models/{name}.pkl')
    yp = m.predict(val)
    rows.append({'model': name,
                 'MSE': float(np.mean((yp - y_true) ** 2)),
                 'MAE': float(np.mean(np.abs(yp - y_true))),
                 'trained_on': 'periods 0-4 (identical)'})

# OOD reference: the authors' published model
pub = lgb.Booster(model_file='./saved_model/bicb_model/cost_model.txt')
Xb = val[DIRECT_FEATS].copy(); Xb['advertiser_id'] = Xb['advertiser_id'].astype(int)
yp = pub.predict(Xb)
rows.append({'model': 'LightGBM-published (OOD ref)',
             'MSE': float(np.mean((yp - y_true) ** 2)),
             'MAE': float(np.mean(np.abs(yp - y_true))),
             'trained_on': 'authors LP-optimum augmentation'})

df = pd.DataFrame(rows).sort_values('MSE').reset_index(drop=True)
os.makedirs('./results', exist_ok=True)
df.to_csv('./results/offline.csv', index=False)
print('\n=== Offline accuracy on period-5 (log(cost+1)), identical training data ===')
print(df.to_string(index=False, float_format='%.4f'))
print('\nSaved results/offline.csv')
