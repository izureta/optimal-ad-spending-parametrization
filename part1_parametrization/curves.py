import numpy as np
import pandas as pd

def spending_curve(
    market_prices: np.ndarray,
    pvalues: np.ndarray,
    lambdas: np.ndarray,
    auction: str = "second",
) -> np.ndarray:

    bids = np.outer(lambdas, pvalues)
    wins = bids > market_prices[np.newaxis, :]

    if auction == "second":
        spends = (wins * market_prices[np.newaxis, :]).sum(axis=1)
    elif auction == "first":
        spends = (wins * bids).sum(axis=1)
    else:
        raise ValueError(f"auction must be 'second' or 'first', got '{auction}'")

    return spends

def make_lambda_grid(df_adv: pd.DataFrame, n_points: int = 300) -> np.ndarray:
    mask = df_adv["pvalue"] > 0
    lambda_prod = float(np.median(
        df_adv.loc[mask, "bid"] / df_adv.loc[mask, "pvalue"]
    ))
    return np.linspace(0, 2 * lambda_prod, n_points), lambda_prod

def get_ground_truth(df_adv: pd.DataFrame, n_grid: int = 300, auction: str = "second"):
    market_prices = df_adv["market_price"].values
    pvalues = df_adv["pvalue"].values

    lambdas, lambda_prod = make_lambda_grid(df_adv, n_grid)
    spends = spending_curve(market_prices, pvalues, lambdas, auction)

    return lambdas, spends, lambda_prod
