"""
Ground-truth spending curves S(b) from auction logs.

Given a set of impressions (market_price, pvalue) for one advertiser-day,
we sweep over bid multipliers lambda and compute:

  Second-price:  S2nd(lambda) = sum_i  market_price_i * 1[lambda * pvalue_i > market_price_i]
  First-price:   S1st(lambda) = sum_i  lambda*pvalue_i * 1[lambda * pvalue_i > market_price_i]

Both are monotone non-decreasing by construction.
"""

import numpy as np
import pandas as pd


def spending_curve(
    market_prices: np.ndarray,
    pvalues: np.ndarray,
    lambdas: np.ndarray,
    auction: str = "second",
) -> np.ndarray:
    """
    Compute S(lambda) for each lambda in the grid.

    Parameters
    ----------
    market_prices : (N,)  leastWinningCost for each impression
    pvalues       : (N,)  conversion probability for each impression
    lambdas       : (M,)  bid multiplier grid to evaluate
    auction       : 'second' or 'first'

    Returns
    -------
    spends : (M,)  total spend at each lambda
    """
    # bids[i, j] = lambdas[i] * pvalues[j]
    bids = np.outer(lambdas, pvalues)          # (M, N)
    wins = bids > market_prices[np.newaxis, :] # (M, N)

    if auction == "second":
        spends = (wins * market_prices[np.newaxis, :]).sum(axis=1)
    elif auction == "first":
        spends = (wins * bids).sum(axis=1)
    else:
        raise ValueError(f"auction must be 'second' or 'first', got '{auction}'")

    return spends


def make_lambda_grid(df_adv: pd.DataFrame, n_points: int = 300) -> np.ndarray:
    """
    Build a lambda grid from 0 to 2x the inferred production lambda.
    Uses the bid/pvalue ratio distribution in data.
    """
    mask = df_adv["pvalue"] > 0
    lambda_prod = float(np.median(
        df_adv.loc[mask, "bid"] / df_adv.loc[mask, "pvalue"]
    ))
    return np.linspace(0, 2 * lambda_prod, n_points), lambda_prod


def get_ground_truth(df_adv: pd.DataFrame, n_grid: int = 300, auction: str = "second"):
    """
    Full ground-truth S(lambda) curve for one advertiser-day.

    Returns
    -------
    lambdas   : (n_grid,)
    spends    : (n_grid,)
    lambda_prod : float  inferred production lambda
    """
    market_prices = df_adv["market_price"].values
    pvalues = df_adv["pvalue"].values

    lambdas, lambda_prod = make_lambda_grid(df_adv, n_grid)
    spends = spending_curve(market_prices, pvalues, lambdas, auction)

    return lambdas, spends, lambda_prod
