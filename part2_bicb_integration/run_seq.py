import subprocess, sys
N = sys.argv[1] if len(sys.argv) > 1 else '3'   # число рекламодателей
models = ['LightGBM','CatBoost','HillMeta','PowerLawMeta','PiecewisePLMeta','SplineMeta','GPMeta']
for m in models:
    print(f'### {m} (N={N}) ###', flush=True)
    subprocess.run([sys.executable,'eval_downstream.py', m, N])
print('ALL DOWNSTREAM DONE', flush=True)
