"""
Smoke-test: убедиться, что GPMonotone встаёт в общий пайплайн и даёт
разумное качество на одной кривой AuctionNet, прежде чем гонять полный sweep.

Запуск (из spending_fn/):
    python smoke_gp.py

Что делает:
  1. Загружает период 7 AuctionNet.
  2. Берёт одного рекламодателя (adv_id = 5 по умолчанию).
  3. Строит эталонную кривую S(λ) в обоих форматах аукциона.
  4. Сэмплирует три режима: oracle (150 точек), type1 (N=20),
     type2 (n_buckets=20).
  5. Подгоняет все модели из ALL_MODELS и печатает таблицу wrRMSE +
     monotonicity_violation_rate.
  6. Сохраняет графики в plots/smoke_gp_<auction>_<regime>.png
     для визуальной проверки.
"""

import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.loader import load_period, get_advertiser_day, infer_lambda
from sampling import sample_oracle, sample_type1, sample_type2
from models import ALL_MODELS

ZIP = os.path.join(HERE, "..", "autoBidding_general_track_final_data_period_7-8.zip")
PLOTDIR = os.path.join(HERE, "..", "plots")
os.makedirs(PLOTDIR, exist_ok=True)

ADV_ID = 5
AUCTIONS = ["second", "first"]

COLORS = {
    "power_law":    "#4C72B0",
    "hill":         "#DD8452",
    "piecewise_pl": "#55A868",
    "mono_spline":  "#C44E52",
    "gp_mono":      "#8172B2",
}


def make_training_set(mp, pv, lp, regime, auction, seed=0):
    if regime == "oracle":
        return sample_oracle(mp, pv, lp, n_grid=150, auction=auction)
    if regime == "type1":
        return sample_type1(mp, pv, lp, n_points=20, width=0.1,
                            auction=auction, seed=seed)
    if regime == "type2":
        return sample_type2(mp, pv, lp, n_buckets=20, explore_rate=0.1,
                            auction=auction, seed=seed)
    raise ValueError(regime)


def evaluate_all(lam_tr, s_tr, lam_gt, s_gt, lp):
    rows = []
    fitted = {}
    for M in ALL_MODELS:
        t0 = time.time()
        try:
            m = M().fit(lam_tr, s_tr)
            rrmse = m.relative_rmse(lam_gt, s_gt)
            wrrmse = m.weighted_relative_rmse(lam_gt, s_gt, lp)
            viol = m.monotonicity_violation_rate(lam_gt)
            fitted[m.name] = m
            dt = time.time() - t0
            rows.append((m.name, rrmse, wrrmse, viol, dt))
        except Exception as e:
            rows.append((M().name, float("nan"), float("nan"), float("nan"), 0.0))
            print(f"  ! {M().name} failed: {e}")
    return rows, fitted


def plot_fit(lam_gt, s_gt, lam_tr, s_tr, fitted, title, fname):
    plt.figure(figsize=(9, 5.5))
    plt.plot(lam_gt, s_gt, "k-", lw=1.4, label="Ground truth", zorder=10)
    plt.plot(lam_tr, s_tr, "k.", ms=5, alpha=0.5, label="Train", zorder=9)
    for name, m in fitted.items():
        plt.plot(lam_gt, m.predict(lam_gt), "-",
                 color=COLORS.get(name, "gray"), lw=1.3, label=name, alpha=0.85)
    plt.title(title)
    plt.xlabel(r"$\lambda$")
    plt.ylabel(r"$S(\lambda)$")
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(PLOTDIR, fname)
    plt.savefig(out, dpi=110, bbox_inches="tight")
    plt.close()
    print(f"  saved {fname}")


def print_table(rows, header):
    print(f"\n  {header}")
    print(f"    {'model':<16} {'rRMSE':>8} {'wrRMSE':>9} {'viol':>7} {'time':>7}")
    print("    " + "-" * 52)
    for name, rrmse, wrrmse, viol, dt in rows:
        print(f"    {name:<16} {rrmse:>8.4f} {wrrmse:>9.4f} {viol:>7.3f} {dt:>6.2f}s")


def main():
    print(f"Loading period 7 from {ZIP}")
    t0 = time.time()
    df7 = load_period(ZIP, 7)
    print(f"  {df7.shape[0]:,} rows ({time.time()-t0:.1f}s)")

    adv = get_advertiser_day(df7, float(ADV_ID), 7)
    mp = adv["market_price"].values
    pv = adv["pvalue"].values
    lp = infer_lambda(adv)
    print(f"\nAdvertiser {ADV_ID}: N_auctions={len(mp):,}, λ_prod={lp:.3f}")

    for auction in AUCTIONS:
        print(f"\n=== {auction.upper()}-price ===")
        lam_gt, s_gt = sample_oracle(mp, pv, lp, n_grid=300, auction=auction)
        for regime in ["oracle", "type1", "type2"]:
            lam_tr, s_tr = make_training_set(mp, pv, lp, regime, auction)
            if len(lam_tr) < 2:
                print(f"  [{regime}] skipped — too few training points")
                continue
            rows, fitted = evaluate_all(lam_tr, s_tr, lam_gt, s_gt, lp)
            print_table(rows, header=f"[{regime}] N_train = {len(lam_tr)}")
            plot_fit(lam_gt, s_gt, lam_tr, s_tr, fitted,
                     title=f"Adv {ADV_ID} — {auction}-price — {regime} (N={len(lam_tr)})",
                     fname=f"smoke_gp_{auction}_{regime}.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
