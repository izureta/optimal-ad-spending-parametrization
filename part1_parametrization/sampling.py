import numpy as np
from curves import spending_curve

def sample_oracle(
    market_prices: np.ndarray,
    pvalues: np.ndarray,
    lambda_prod: float,
    n_grid: int = 300,
    auction: str = "second",
) -> tuple[np.ndarray, np.ndarray]:
    lambdas = np.linspace(0, 2 * lambda_prod, n_grid)
    spends = spending_curve(market_prices, pvalues, lambdas, auction)
    return lambdas, spends

def sample_type1(
    market_prices: np.ndarray,
    pvalues: np.ndarray,
    lambda_prod: float,
    n_points: int,
    width: float = 0.1,
    auction: str = "second",
    seed = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lambdas = rng.uniform(lambda_prod * (1 - width), lambda_prod * (1 + width), n_points)
    spends = spending_curve(market_prices, pvalues, lambdas, auction)
    return lambdas, spends

def sample_type2(
    market_prices: np.ndarray,
    pvalues: np.ndarray,
    lambda_prod: float,
    n_buckets: int = 20,
    explore_rate: float = 0.1,
    auction: str = "second",
    seed = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    N = len(market_prices)
    n_explore = max(1, int(N * explore_rate))

    explore_idx = rng.choice(N, n_explore, replace=False)
    x = rng.uniform(0, 2, n_explore)

    bids_out, spends_out = [], []
    bucket_edges = np.linspace(0, 2, n_buckets + 1)

    for k in range(n_buckets):
        mask = (x >= bucket_edges[k]) & (x < bucket_edges[k + 1])
        idx_k = explore_idx[mask]
        if len(idx_k) == 0:
            continue

        x_mid = (bucket_edges[k] + bucket_edges[k + 1]) / 2
        b_k = x_mid * lambda_prod

        mp_k = market_prices[idx_k]
        pv_k = pvalues[idx_k]

        if auction == "second":
            wins = b_k * pv_k > mp_k
            spend_k = mp_k[wins].sum()
        else:
            eff_bids = b_k * pv_k
            wins = eff_bids > mp_k
            spend_k = eff_bids[wins].sum()

        upscale = N / len(idx_k)
        bids_out.append(b_k)
        spends_out.append(spend_k * upscale)

    return np.array(bids_out), np.array(spends_out)
