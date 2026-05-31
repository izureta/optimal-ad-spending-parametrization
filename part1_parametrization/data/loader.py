import zipfile
import pandas as pd
import numpy as np
from pathlib import Path

NEEDED_COLS = [
    "deliveryPeriodIndex",
    "advertiserNumber",
    "pValue",
    "leastWinningCost",
    "bid",
    "timeStepIndex",
]

def load_period(zip_path, period: int) -> pd.DataFrame:
    zip_path = Path(zip_path)
    csv_name = f"period-{period}.csv"

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, usecols=NEEDED_COLS)

    df = df.rename(columns={
        "deliveryPeriodIndex": "period",
        "advertiserNumber":    "advertiser",
        "pValue":              "pvalue",
        "leastWinningCost":    "market_price",
        "timeStepIndex":       "timestep",
    })

    df = df[df["market_price"] > 0].reset_index(drop=True)
    return df[["period", "advertiser", "pvalue", "market_price", "bid", "timestep"]]

def load_periods(zip_path, periods: list) -> pd.DataFrame:
    frames = [load_period(zip_path, p) for p in periods]
    return pd.concat(frames, ignore_index=True)

def get_advertiser_day(df: pd.DataFrame, advertiser: int, period: int) -> pd.DataFrame:
    mask = (df["advertiser"] == advertiser) & (df["period"] == period)
    return df[mask].reset_index(drop=True)

def infer_lambda(df_adv: pd.DataFrame) -> float:
    mask = df_adv["pvalue"] > 0
    return float(np.median(df_adv.loc[mask, "bid"] / df_adv.loc[mask, "pvalue"]))
