import subprocess, sys
models = ['LightGBM','CatBoost','HillMeta','PowerLawMeta','PiecewisePLMeta','SplineMeta','GPMeta']
for m in models:
    print(f'### {m} ###', flush=True)
    subprocess.run([sys.executable,'eval_downstream.py', m, '3'])
print('ALL DOWNSTREAM DONE', flush=True)
