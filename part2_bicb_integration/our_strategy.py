"""BiCB strategy variant using our GPMetaAlpha cost Time Machine.

Only the COST predictor is replaced; the click predictor stays the published
LightGBM (cost is the bottleneck we improve). Anchor caching makes inference
fast: for a fixed (now_ts, qu, ql), the 12 anchors per remaining time-step are
predicted once and reused across the binary search over p.
"""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

from bidding_train_env.strategy.bicb_bidding_strategy import BiCBBiddingStrategy
from gpmeta_model import GPMetaAlpha, CTX

NUM = ['budget','time_step_index','cpc_upper','cpc_lower','p','qu','ql','alpha','beta']
FEATURE_COLS = ['advertiser_id'] + NUM


class GPMetaBiddingStrategy(BiCBBiddingStrategy):
    _initialized = False

    def __init__(self, budget=100, name='GPMetaBiddingStrategy', max_ts=1439,
                 advertiser_id=-1, cpc_upper=1e8, cpc_lower=0):
        super().__init__(budget, name, max_ts, advertiser_id, cpc_upper, cpc_lower)
        self._anchor_cache = {}

    @classmethod
    def _initialize(cls):
        if cls._initialized:
            return
        cls._initialized = True
        here = os.path.dirname(os.path.realpath(__file__))
        cls.cost_model = joblib.load(os.path.join(here, 'saved_model',
                                                   'gpmeta_alpha.pkl'))
        model_path = os.path.join(here, 'saved_model', 'bicb_model')
        cls.model_clk = lgb.Booster(model_file=f'{model_path}/clk_model.txt')

    # ── cached anchor predictions for cost ────────────────────────────
    def _cost_anchors(self, now_ts, qu, ql):
        key = (now_ts, round(float(qu), 8), round(float(ql), 8))
        if key not in self._anchor_cache:
            ts = np.arange(now_ts, self.max_ts + 1)
            ctx = pd.DataFrame({
                'advertiser_id': self.advertiser_id,
                'budget': self.budget,
                'time_step_index': ts,
                'cpc_upper': self.cpc_upper,
                'cpc_lower': self.cpc_lower,
                'qu': qu, 'ql': ql,
            })[CTX]
            self._anchor_cache[key] = self.cost_model.predict_anchor_matrix(ctx)
        return self._anchor_cache[key]

    def calc_cost_and_clk(self, now_ts, p, qu, ql):
        # cost via cached anchors + alpha interpolation
        A = self._cost_anchors(now_ts, qu, ql)            # (n_remaining, 12)
        alpha = self.cpc_upper / (p + qu - ql + 1e-8)
        log_cost = self.cost_model.predict_logcost_at_alpha(
            A, np.full(A.shape[0], alpha))
        y_cost = np.exp(log_cost) - 1.0
        cost = np.maximum(np.sum(y_cost), 0) * self.pcost_calibration_factor

        # clicks via published LightGBM (unchanged)
        lst = []
        for ts in range(now_ts, self.max_ts + 1):
            lst.append({
                'advertiser_id': self.advertiser_id, 'budget': self.budget,
                'cpc_upper': self.cpc_upper, 'cpc_lower': self.cpc_lower,
                'time_step_index': ts, 'p': p, 'qu': qu, 'ql': ql,
                'alpha': alpha,
                'beta': (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8),
            })
        X = pd.DataFrame(lst)[FEATURE_COLS]
        y_clk = np.exp(self.model_clk.predict(X, n_jobs=max(os.cpu_count()-1, 1))) - 1.0
        clk = np.maximum(np.sum(y_clk), 0) * self.pclick_calibration_factor
        return cost, clk

    def calc_slice_raw_cost_and_clk(self, now_ts, p, qu, ql):
        A = self._cost_anchors(now_ts, qu, ql)
        alpha = self.cpc_upper / (p + qu - ql + 1e-8)
        # only the now_ts slice (first row of remaining range)
        log_cost = self.cost_model.predict_logcost_at_alpha(
            A[:1], np.array([alpha]))
        cost = float(np.maximum(np.exp(log_cost[0]) - 1.0, 0))
        row = {
            'advertiser_id': self.advertiser_id, 'budget': self.budget,
            'cpc_upper': self.cpc_upper, 'cpc_lower': self.cpc_lower,
            'time_step_index': now_ts, 'p': p, 'qu': qu, 'ql': ql,
            'alpha': alpha,
            'beta': (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8),
        }
        X = pd.DataFrame([row])[FEATURE_COLS]
        clk = float(np.maximum(np.exp(self.model_clk.predict(X)) - 1.0, 0))
        return cost, clk

    def bidding(self, *args, **kwargs):
        # reset per-timestep cache to bound memory (anchors depend on now_ts)
        if len(self._anchor_cache) > 200:
            self._anchor_cache.clear()
        return super().bidding(*args, **kwargs)
