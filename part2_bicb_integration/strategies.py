import os
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

from bidding_train_env.strategy.bicb_bidding_strategy import BiCBBiddingStrategy
from spending_tm.models import CTX, DIRECT_FEATS

_HERE = os.path.dirname(os.path.realpath(__file__))
_CLK = os.path.join(_HERE, 'saved_model', 'bicb_model', 'clk_model.txt')

class _Base(BiCBBiddingStrategy):
    MODEL_NAME = None
    _initialized = False

    def __init__(self, budget=100, name=None, max_ts=1439, advertiser_id=-1,
                 cpc_upper=1e8, cpc_lower=0):
        super().__init__(budget, name or self.MODEL_NAME, max_ts,
                         advertiser_id, cpc_upper, cpc_lower)
        self._cache = {}

    @classmethod
    def _initialize(cls):
        if cls._initialized:
            return
        cls._initialized = True
        cls.cost_model = joblib.load(
            os.path.join(_HERE, 'results', 'models', f'{cls.MODEL_NAME}.pkl'))
        cls.model_clk = lgb.Booster(model_file=_CLK)

    def _clk(self, now_ts, p, qu, ql, alpha):
        beta = (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8)
        rows = [{'advertiser_id': self.advertiser_id, 'budget': self.budget,
                 'cpc_upper': self.cpc_upper, 'cpc_lower': self.cpc_lower,
                 'time_step_index': ts, 'p': p, 'qu': qu, 'ql': ql,
                 'alpha': alpha, 'beta': beta}
                for ts in range(now_ts, self.max_ts + 1)]
        X = pd.DataFrame(rows)[DIRECT_FEATS]
        y = np.exp(self.model_clk.predict(X, n_jobs=max(os.cpu_count() - 1, 1))) - 1.0
        return np.maximum(np.sum(y), 0) * self.pclick_calibration_factor

    def bidding(self, *a, **k):
        if len(self._cache) > 300:
            self._cache.clear()
        return super().bidding(*a, **k)

class StructuralStrategy(_Base):

    def _params(self, now_ts, qu, ql):
        key = (now_ts, round(float(qu), 8), round(float(ql), 8))
        if key not in self._cache:
            ts = np.arange(now_ts, self.max_ts + 1)
            ctx = pd.DataFrame({'advertiser_id': self.advertiser_id,
                                'budget': self.budget, 'time_step_index': ts,
                                'cpc_upper': self.cpc_upper,
                                'cpc_lower': self.cpc_lower,
                                'qu': qu, 'ql': ql})[CTX]
            self._cache[key] = self.cost_model.predict_params(ctx)
        return self._cache[key]

    def calc_cost_and_clk(self, now_ts, p, qu, ql):
        P = self._params(now_ts, qu, ql)
        alpha = self.cpc_upper / (p + qu - ql + 1e-8)
        logc = self.cost_model.eval_logcost(P, np.full(P.shape[0], alpha))
        cost = np.maximum(np.sum(np.exp(logc) - 1.0), 0) * self.pcost_calibration_factor
        return cost, self._clk(now_ts, p, qu, ql, alpha)

    def calc_slice_raw_cost_and_clk(self, now_ts, p, qu, ql):
        P = self._params(now_ts, qu, ql)[:1]
        alpha = self.cpc_upper / (p + qu - ql + 1e-8)
        logc = self.cost_model.eval_logcost(P, np.array([alpha]))
        cost = float(np.maximum(np.exp(logc[0]) - 1.0, 0))
        beta = (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8)
        X = pd.DataFrame([{'advertiser_id': self.advertiser_id, 'budget': self.budget,
                           'cpc_upper': self.cpc_upper, 'cpc_lower': self.cpc_lower,
                           'time_step_index': now_ts, 'p': p, 'qu': qu, 'ql': ql,
                           'alpha': alpha, 'beta': beta}])[DIRECT_FEATS]
        clk = float(np.maximum(np.exp(self.model_clk.predict(X)) - 1.0, 0))
        return cost, clk

class DirectStrategy(_Base):

    _I = {'p': 5, 'qu': 6, 'ql': 7, 'alpha': 8, 'beta': 9}

    def _base_block(self, now_ts):
        key = now_ts
        if key not in self._cache:
            ts = np.arange(now_ts, self.max_ts + 1, dtype=float)
            A = np.zeros((len(ts), 10), dtype=float)
            A[:, 0] = self.advertiser_id
            A[:, 1] = self.budget
            A[:, 2] = ts
            A[:, 3] = self.cpc_upper
            A[:, 4] = self.cpc_lower
            self._cache[key] = A
        return self._cache[key]

    def _fill(self, A, p, qu, ql, alpha, beta):
        A = A.copy()
        A[:, 5] = p; A[:, 6] = qu; A[:, 7] = ql; A[:, 8] = alpha; A[:, 9] = beta
        return A

    def calc_cost_and_clk(self, now_ts, p, qu, ql):
        alpha = self.cpc_upper / (p + qu - ql + 1e-8)
        beta = (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8)
        A = self._fill(self._base_block(now_ts), p, qu, ql, alpha, beta)
        cost = np.maximum(np.sum(np.exp(self.cost_model.predict_np(A)) - 1.0), 0) \
            * self.pcost_calibration_factor
        clk = np.maximum(np.sum(np.exp(self.model_clk.predict(A)) - 1.0), 0) \
            * self.pclick_calibration_factor
        return cost, clk

    def calc_slice_raw_cost_and_clk(self, now_ts, p, qu, ql):
        alpha = self.cpc_upper / (p + qu - ql + 1e-8)
        beta = (self.cpc_upper * qu - self.cpc_lower * ql) / (p + qu - ql + 1e-8)
        A = self._fill(self._base_block(now_ts)[:1], p, qu, ql, alpha, beta)
        cost = float(np.maximum(np.exp(self.cost_model.predict_np(A)[0]) - 1.0, 0))
        clk = float(np.maximum(np.exp(self.model_clk.predict(A)[0]) - 1.0, 0))
        return cost, clk

def make_strategy(model_name):
    from spending_tm.models import STRUCTURAL
    base = StructuralStrategy if model_name in STRUCTURAL else DirectStrategy
    return type(f'{model_name}Strategy', (base,),
               {'MODEL_NAME': model_name, '_initialized': False})
