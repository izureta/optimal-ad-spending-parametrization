"""Quick visual sanity check: second vs first price curves on toy data."""

import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from curves import get_ground_truth

rng = np.random.default_rng(42)
n = 5000
market_prices = rng.uniform(0.05, 1.0, n)
pvalues = rng.uniform(0.001, 0.05, n)
lambda_prod = 20.0

df = pd.DataFrame({
    "market_price": market_prices,
    "pvalue": pvalues,
    "bid": lambda_prod * pvalues,
    "period": 7, "advertiser": 0, "timestep": 0,
})

lam2, s2, lp = get_ground_truth(df, n_grid=300, auction="second")
lam1, s1, _  = get_ground_truth(df, n_grid=300, auction="first")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, lam, s, title in [
    (axes[0], lam2, s2, "Second-price (GSP)"),
    (axes[1], lam1, s1, "First-price"),
]:
    ax.plot(lam, s, lw=2)
    ax.axvline(lambda_prod, color="red", linestyle="--", label=f"λ_prod = {lambda_prod}")
    ax.set_xlabel("λ (bid multiplier)")
    ax.set_ylabel("Total spend S(λ)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("toy_curves.png", dpi=120)
print("Saved toy_curves.png")
