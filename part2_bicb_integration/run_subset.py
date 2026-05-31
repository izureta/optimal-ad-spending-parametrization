"""Run BiCB Algorithm 1 offline eval on a subset of advertisers.

Usage: python run_subset.py <strategy> <n_advertisers>
  strategy in {bicb, gpmeta}
Outputs per-advertiser Revenue, Cost, Click, CPC, BR and aggregate.
"""
import os, sys, math, time, datetime
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from bidding_train_env.dataloader.test_dataloader import TestDataLoader
from bidding_train_env.environment.offline_env import OfflineEnv
from bidding_train_env.strategy.bicb_bidding_strategy import BiCBBiddingStrategy
from our_strategy import GPMetaBiddingStrategy

STRATS = {'bicb': BiCBBiddingStrategy, 'gpmeta': GPMetaBiddingStrategy}


def run(strategy_cls, n_adv, out_csv):
    loader = TestDataLoader(file_path='./data/bidding_period_5.csv')
    env = OfflineEnv()
    keys = loader.keys[:n_adv]
    rows = []
    for key in keys:
        dp, adv, budget, cu, cl, max_ts = key
        agent = strategy_cls(budget=budget, max_ts=max_ts, advertiser_id=adv,
                             cpc_upper=cu, cpc_lower=cl)
        ts_lst, p_values, lwc, pctrs = loader.mock_data(key)
        rewards = np.zeros(len(ts_lst)); clicks = np.zeros(len(ts_lst))
        history = {k: [] for k in
                   ['historyBids','historyAuctionResult',
                    'historyImpressionResult','historyLeastWinningCost',
                    'historyPValueInfo']}
        st = datetime.datetime.now()
        for idx, t in enumerate(ts_lst):
            pv = p_values[t]; lw = lwc[t]; pc = pctrs[t]
            if agent.remaining_budget < env.min_remaining_budget:
                bid = np.zeros(pv.shape[0])
            else:
                bid = agent.bidding(t, pv, history['historyPValueInfo'],
                                    history['historyBids'],
                                    history['historyAuctionResult'],
                                    history['historyImpressionResult'],
                                    history['historyLeastWinningCost'])
            tv, tc, tk, ts_stat = env.simulate_ad_bidding(pv, pc, bid, lw)
            ocr = max((np.sum(tc) - agent.remaining_budget) / (np.sum(tc)+1e-4), 0)
            while ocr > 0:
                win = np.where(ts_stat == 1)[0]
                N = math.ceil(len(win) * ocr)
                bid[win[-N:]] = 0
                tv, tc, tk, ts_stat = env.simulate_ad_bidding(pv, pc, bid, lw)
                ocr = max((np.sum(tc) - agent.remaining_budget)/(np.sum(tc)+1e-4), 0)
            agent.remaining_budget -= np.sum(tc)
            rewards[idx] = np.sum(tv); clicks[idx] = np.sum(tk)
            history['historyPValueInfo'].append(
                np.array([(pv[i], 0.0) for i in range(pv.shape[0])]))
            history['historyBids'].append(bid)
            history['historyLeastWinningCost'].append(lw)
            history['historyAuctionResult'].append(
                np.array([(ts_stat[i], tk[i], tc[i]) for i in range(ts_stat.shape[0])]))
            history['historyImpressionResult'].append(
                np.array([(tv[i], tv[i]) for i in range(pv.shape[0])]))
        dur = (datetime.datetime.now() - st).total_seconds()
        all_r = float(np.sum(rewards)); all_c = float(agent.budget - agent.remaining_budget)
        all_k = float(np.sum(clicks)); cpc = all_c / (all_k + 1e-10)
        br = all_c / (budget + 1e-10)
        rows.append({'advertiser_id': int(adv), 'budget': budget,
                     'cpc_upper': cu, 'cpc_lower': cl,
                     'reward': all_r, 'cost': all_c, 'click': all_k,
                     'cpc_real': cpc, 'BR': br, 'sec': dur})
        print(f'  adv {int(adv):3d}  reward={all_r:9.2f} cost={all_c:9.1f} '
              f'BR={br:5.2f} cpc={cpc:5.2f} (cu={cu},cl={cl})  {dur:.0f}s',
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f'\n=== {strategy_cls.__name__} on {len(keys)} advertisers ===')
    print(f'Revenue_sum={df.reward.sum():.2f}  Cost_sum={df.cost.sum():.1f}  '
          f'Click_sum={df.click.sum():.1f}  mean_BR={df.BR.mean():.3f}')
    return df


if __name__ == '__main__':
    strat = STRATS[sys.argv[1]]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    out = f'./eval_{sys.argv[1]}_{n}adv.csv'
    t0 = time.time()
    run(strat, n, out)
    print(f'total {time.time()-t0:.0f}s -> {out}')
