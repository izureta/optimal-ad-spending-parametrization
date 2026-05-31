import warnings; warnings.filterwarnings('ignore')
import glob, time, joblib
import numpy as np, pandas as pd
from gpmeta_model import GPMetaAlpha, CTX

print('Loading train data...', flush=True)
df = pd.concat([pd.read_csv(f) for f in
                sorted(glob.glob('./data/train_fast/*_train.csv'))],
               ignore_index=True)
print(f'  {len(df):,} rows', flush=True)

t0 = time.time()
model = GPMetaAlpha().fit(df)
print(f'Trained in {time.time()-t0:.0f}s', flush=True)
joblib.dump(model, './saved_model/gpmeta_alpha.pkl')
print('Saved ./saved_model/gpmeta_alpha.pkl', flush=True)

# Quick offline sanity on period 5 (if generated); else on holdout
hold = df.sample(frac=0.05, random_state=0)
yp = model.predict(hold)
yt = np.log(hold['pcost_sum'].values + 1.0)
print(f'Holdout MSE={np.mean((yp-yt)**2):.4f} MAE={np.mean(np.abs(yp-yt)):.4f}',
      flush=True)
