import warnings; warnings.filterwarnings('ignore')
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from data.loader import load_period, get_advertiser_day, infer_lambda
from sampling import sample_oracle
from models import ALL_MODELS

ZIP = sys.argv[1] if len(sys.argv) > 1 else 'autoBidding_general_track_final_data_period_7-8.zip'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6        # число рекламодателей
ADV = [0, 5, 10, 20, 30, 40, 1, 7, 12, 22, 33, 41][:N]

df = load_period(ZIP, 7)
res = {M().name: [] for M in ALL_MODELS}
for a in ADV:
    adv = get_advertiser_day(df, float(a), 7)
    mp, pv = adv['market_price'].values, adv['pvalue'].values
    lp = infer_lambda(adv)
    lam, s = sample_oracle(mp, pv, lp, n_grid=300, auction='second')
    for M in ALL_MODELS:
        m = M().fit(lam, s)
        res[m.name].append(m.weighted_relative_rmse(lam, s, lp))

print(f'Oracle wrRMSE (median over N={len(ADV)} advertisers, second price):')
for name, vals in sorted(res.items(), key=lambda kv: np.median(kv[1])):
    print(f'  {name:14s} {np.median(vals):.4f}')
