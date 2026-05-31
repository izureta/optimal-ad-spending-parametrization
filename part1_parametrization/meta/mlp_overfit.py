import warnings; warnings.filterwarnings('ignore')
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor

from data.loader import load_period
from models.hill import _hill
from compare import (build_adv_data, wrrmse, _hill_encode, _hill_decode,
                     _CBMultiOutput)

ZIP = sys.argv[1] if len(sys.argv) > 1 else \
    'autoBidding_general_track_final_data_period_7-8.zip'


def _build(kind):
    if kind == 'ridge':
        return MultiOutputRegressor(
            Pipeline([('s', StandardScaler()), ('e', Ridge(alpha=1.0))]))
    if kind == 'catboost':
        return _CBMultiOutput(iterations=400, learning_rate=0.05, depth=5,
                              loss_function='RMSE', verbose=0, random_seed=42)
    return MultiOutputRegressor(Pipeline([
        ('s', StandardScaler()),
        ('e', MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=3000,
                           alpha=1e-4, random_state=42))]))


def evalit(kind, tr, teb):
    Xs, Ys = [], []
    for r in tr:
        y = _hill_encode(r['feat'], r['hill_K'], r['hill_n'], r['hill_smax'])
        if y is not None:
            Xs.append(r['feat'])
            Ys.append(y)
    est = _build(kind)
    est.fit(np.array(Xs), np.array(Ys))

    def wr(recs):
        v = []
        for r in recs:
            lp = est.predict(r['feat'].reshape(1, -1))[0]
            K, n, sm = _hill_decode(lp, r['feat'])
            pred = np.maximum(_hill(r['lam_grid'], sm, K, n), 0.0)
            v.append(wrrmse(pred, r['s_oracle'], r['lam_grid'], r['lam_prod']))
        return float(np.median(v))

    tr_w = wr(tr)                                        # in-sample (period 7)
    te_w = wr([teb[r['adv_id']] for r in tr if r['adv_id'] in teb])  # period 8
    return tr_w, te_w


if __name__ == '__main__':
    print('Loading period 7 (train) and 8 (test)...', flush=True)
    tr = build_adv_data(load_period(ZIP, 7))
    te = build_adv_data(load_period(ZIP, 8))
    both = {r['adv_id'] for r in tr} & {r['adv_id'] for r in te}
    tr = [r for r in tr if r['adv_id'] in both]
    teb = {r['adv_id']: r for r in te if r['adv_id'] in both}
    print(f'Advertisers: {len(tr)}\n')

    print('Base regressor   train    test    gap')
    print('-' * 40)
    for kind in ('ridge', 'catboost', 'mlp'):
        a, b = evalit(kind, tr, teb)
        print(f'  {kind:12s}  {a:.3f}   {b:.3f}   x{b/a:.1f}')
