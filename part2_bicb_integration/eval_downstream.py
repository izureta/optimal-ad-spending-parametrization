"""Downstream BiCB Algorithm-1 evaluation for a chosen candidate.

Runs the full BiCB bid strategy on the first N advertisers of period 5 with
the cost Time Machine swapped for the named candidate (trained on identical
data via train_all.py). Reports Revenue / Clicks / Cost / Budget-utilisation.

Usage:  python eval_downstream.py <model_name> <n_advertisers>
  model_name in: LightGBM CatBoost HillMeta PowerLawMeta PiecewisePLMeta
                 SplineMeta GPMeta
Output: results/downstream_<model>_<n>adv.csv
"""
import os, sys, math, time, datetime
import numpy as np, pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from bidding_train_env.dataloader.test_dataloader import TestDataLoader
from bidding_train_env.environment.offline_env import OfflineEnv
from strategies import make_strategy


def run(model_name, n_adv):
    Strat = make_strategy(model_name)
    loader = TestDataLoader(file_path='./data/bidding_period_5.csv')
    env = OfflineEnv()
    rows = []
    for key in loader.keys[:n_adv]:
        dp, adv, budget, cu, cl, max_ts = key
        agent = Strat(budget=budget, max_ts=max_ts, advertiser_id=adv,
                      cpc_upper=cu, cpc_lower=cl)
        ts_lst, pvs, lwcs, pctrs = loader.mock_data(key)
        rew = np.zeros(len(ts_lst)); clk = np.zeros(len(ts_lst))
        hist = {k: [] for k in ['historyBids', 'historyAuctionResult',
                                'historyImpressionResult',
                                'historyLeastWinningCost', 'historyPValueInfo']}
        st = datetime.datetime.now()
        for i, t in enumerate(ts_lst):
            pv, lw, pc = pvs[t], lwcs[t], pctrs[t]
            if agent.remaining_budget < env.min_remaining_budget:
                bid = np.zeros(pv.shape[0])
            else:
                bid = agent.bidding(t, pv, hist['historyPValueInfo'],
                                    hist['historyBids'], hist['historyAuctionResult'],
                                    hist['historyImpressionResult'],
                                    hist['historyLeastWinningCost'])
            tv, tc, tk, stt = env.simulate_ad_bidding(pv, pc, bid, lw)
            ocr = max((np.sum(tc) - agent.remaining_budget) / (np.sum(tc) + 1e-4), 0)
            while ocr > 0:
                win = np.where(stt == 1)[0]; N = math.ceil(len(win) * ocr)
                bid[win[-N:]] = 0
                tv, tc, tk, stt = env.simulate_ad_bidding(pv, pc, bid, lw)
                ocr = max((np.sum(tc) - agent.remaining_budget) / (np.sum(tc) + 1e-4), 0)
            agent.remaining_budget -= np.sum(tc)
            rew[i] = np.sum(tv); clk[i] = np.sum(tk)
            hist['historyPValueInfo'].append(np.array([(pv[j], 0.0) for j in range(pv.shape[0])]))
            hist['historyBids'].append(bid)
            hist['historyLeastWinningCost'].append(lw)
            hist['historyAuctionResult'].append(
                np.array([(stt[j], tk[j], tc[j]) for j in range(stt.shape[0])]))
            hist['historyImpressionResult'].append(
                np.array([(tv[j], tv[j]) for j in range(pv.shape[0])]))
        dur = (datetime.datetime.now() - st).total_seconds()
        R = float(np.sum(rew)); C = float(agent.budget - agent.remaining_budget)
        K = float(np.sum(clk))
        rows.append({'model': model_name, 'advertiser_id': int(adv), 'budget': budget,
                     'cpc_upper': cu, 'cpc_lower': cl, 'reward': R, 'cost': C,
                     'click': K, 'cpc_real': C / (K + 1e-10), 'BR': C / (budget + 1e-10),
                     'sec': dur})
        print(f'  [{model_name}] adv {int(adv):3d}  reward={R:9.2f} cost={C:8.1f} '
              f'BR={C/(budget+1e-10):.2f}  {dur:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    out = f'./results/downstream_{model_name}_{n_adv}adv.csv'
    df.to_csv(out, index=False)
    print(f'=== {model_name}: Revenue={df.reward.sum():.1f} Clicks={df.click.sum():.1f} '
          f'Cost={df.cost.sum():.1f} meanBR={df.BR.mean():.3f} -> {out}', flush=True)
    return df


if __name__ == '__main__':
    name = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    t0 = time.time(); run(name, n); print(f'total {time.time()-t0:.0f}s')
