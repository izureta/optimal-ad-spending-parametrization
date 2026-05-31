"""Train ALL Time-Machine candidates on IDENTICAL data (BiCB periods 0-4,
broad-alpha sweep from gen_train_fast.py). Saves one pickle per candidate.

Reproducibility: deterministic seeds inside each model; single training set
shared by every candidate -> controlled comparison.

Run:  python train_all.py
Prereq: python gen_train_fast.py   (creates ./data/train_fast/*_train.csv)
"""
import warnings; warnings.filterwarnings('ignore')
import os, glob, time, joblib
import numpy as np, pandas as pd
from spending_tm.models import ALL_CANDIDATES

OUT = './results/models'; os.makedirs(OUT, exist_ok=True)

print('Loading identical training set (periods 0-4)...', flush=True)
df = pd.concat([pd.read_csv(f) for f in
                sorted(glob.glob('./data/train_fast/*_train.csv'))],
               ignore_index=True)
print(f'  {len(df):,} rows, {df.groupby(ALL_CANDIDATES and ["advertiser_id","time_step_index","qu","ql"]).ngroups:,} contexts',
      flush=True)

for name, cls in ALL_CANDIDATES.items():
    t0 = time.time()
    model = cls().fit(df)
    joblib.dump(model, f'{OUT}/{name}.pkl')
    print(f'  {name:16s} trained in {time.time()-t0:6.1f}s -> {OUT}/{name}.pkl',
          flush=True)
print('All candidates trained on the same data.')
