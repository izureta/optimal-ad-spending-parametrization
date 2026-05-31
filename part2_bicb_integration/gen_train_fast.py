"""Fast vectorized BiCB training-data generator (broad-alpha + qu/ql sweep).

Output rows match BiCB feature format. The model context deliberately
EXCLUDES alpha and beta so that, at inference, the 12 anchor predictions
depend only on (advertiser, budget, time_step, cpc_upper, cpc_lower, qu, ql)
and stay constant across the binary search over p -> can be cached.
"""
import os, glob, datetime
import numpy as np
import pandas as pd

DATA_DIR  = './data'
OUT_DIR   = './data/train_fast'
TS_STRIDE = 10
N_P       = 14
N_QU      = 4
N_QL      = 4


def make_combos(cu, cl):
    p_grid  = np.geomspace(0.001, 1000.0, N_P)
    qu_grid = np.concatenate([[0.0], np.geomspace(0.001, 0.5, N_QU - 1)])
    ql_grid = np.concatenate([[0.0], np.geomspace(0.001, 0.5, N_QL - 1)])
    combos = []
    for p in p_grid:                       # BCB: qu=ql=0
        combos.append((p, 0.0, 0.0))
    for p in p_grid[::2]:                   # CPC-upper exploration
        for qu in qu_grid[1:]:
            combos.append((p, qu, 0.0))
    for p in p_grid[::2]:                   # CPC-lower exploration
        for ql in ql_grid[1:]:
            combos.append((p, 0.0, ql))
    arr = np.array(combos, float)
    p, qu, ql = arr.T
    denom = p + qu - ql + 1e-8
    alpha = cu / denom
    beta  = (cu * qu - cl * ql) / denom
    return p, qu, ql, alpha, beta


def process_file(csv_path, out_dir):
    print(f'{datetime.datetime.now()} reading {csv_path}', flush=True)
    df = pd.read_csv(csv_path)
    rows = []
    gkeys = ['advertiser_id','budget','delivery_period_index',
             'cpc_upper','cpc_lower','max_time_step_index']
    for key, g in df.groupby(gkeys):
        adv, bgt, dp, cu, cl, max_ts = key
        p_a, qu_a, ql_a, al_a, be_a = make_combos(cu, cl)
        ts_groups = g.groupby('time_step_index')
        for ts in np.arange(0, max_ts + 1, TS_STRIDE):
            if ts not in ts_groups.groups:
                continue
            tg = ts_groups.get_group(ts)
            pv  = tg['p_value'].to_numpy()
            lwc = tg['least_winning_cost'].to_numpy()
            pctr = tg['pctr'].to_numpy()
            denom = p_a + qu_a - ql_a + 1e-8
            bid = (cu * pv[:, None] + cu * qu_a[None, :]
                   - cl * ql_a[None, :]) / denom[None, :] + 1e-5
            wins = bid >= lwc[:, None]
            pcost = (wins * (lwc[:, None] * pctr[:, None])).sum(0)
            pclk  = (wins * pctr[:, None]).sum(0)
            for c in range(len(p_a)):
                rows.append({
                    'delivery_period_index': dp, 'advertiser_id': int(adv),
                    'budget': bgt, 'time_step_index': int(ts),
                    'cpc_upper': cu, 'cpc_lower': cl,
                    'p': p_a[c], 'qu': qu_a[c], 'ql': ql_a[c],
                    'alpha': al_a[c], 'beta': be_a[c],
                    'pcost_sum': pcost[c], 'pclk_sum': pclk[c],
                })
        print(f'  adv {int(adv):3d}  rows={len(rows):,}', flush=True)
    out = os.path.join(out_dir, os.path.basename(csv_path).replace('.csv','_train.csv'))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'{datetime.datetime.now()} saved {out} ({len(rows):,} rows)', flush=True)


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA_DIR, 'bidding_period_*.csv')))
    train_files = [f for f in files if 'period_5' not in f]
    for f in train_files:
        process_file(f, OUT_DIR)
