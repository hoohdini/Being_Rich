"""0단계 실험: 이동평균 20개 조합 중 개발 구간 1등은 검증 구간에서도 1등인가?

예: python exp_ma_sweep.py 069500 --tax 0
"""
import argparse
from itertools import product

import numpy as np
import pandas as pd

from backtest import metrics, run
from main import load
from strategies import buy_and_hold, ma_cross

GRID = list(product((5, 10, 20, 30), (40, 60, 90, 120, 200)))
SPLIT = "2021-01-01"
WARMUP = 200  # 가장 긴 이동평균이 채워진 뒤부터 모두 같은 날에 출발


def sharpes(df, tax):
    """(개발, 검증) Sharpe 표. 첫 행은 매수후보유."""
    nets = {"보유": run(df, buy_and_hold(df), tax=tax)}
    nets |= {f"{f}/{s}": run(df, ma_cross(df, f, s), tax=tax) for f, s in GRID}
    nets = pd.DataFrame(nets).iloc[WARMUP:]
    dev = nets.index < SPLIT
    sr = lambda part: part.apply(lambda net: metrics(net)["Sharpe"])
    return pd.DataFrame({"개발": sr(nets[dev]), "검증": sr(nets[~dev])})


def shuffled(df, rng):
    """날짜 순서를 섞어 추세를 없앤 가격. 하루하루의 등락은 그대로 남는다."""
    gap = np.log(df["Open"] / df["Close"].shift()).fillna(0).to_numpy()
    day = np.log(df["Close"] / df["Open"]).to_numpy()
    dev = (df.index < SPLIT).sum()
    order = np.r_[rng.permutation(dev), dev + rng.permutation(len(df) - dev)]  # 구간 안에서만 섞는다
    gap, day = gap[order], day[order]
    close = np.exp((gap + day).cumsum())
    return pd.DataFrame({"Open": close / np.exp(day), "Close": close}, index=df.index)


def best_edge(table):
    """개발 구간 1등이 매수후보유를 앞선 폭."""
    return table["개발"].iloc[1:].max() - table["개발"].iloc[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("symbol")
    p.add_argument("--tax", type=float, default=0.002)
    p.add_argument("--shuffles", type=int, default=500)
    a = p.parse_args()

    df = load(a.symbol, "2010-01-01")
    table = sharpes(df, a.tax)
    ma = table.iloc[1:]
    winner = ma["개발"].idxmax()
    print(table.round(2).sort_values("개발", ascending=False).to_string())
    print(f"\n개발 1등 {winner}: 개발 {ma.loc[winner, '개발']:.2f} -> 검증 {ma.loc[winner, '검증']:.2f}, "
          f"검증 순위 {int(ma['검증'].rank(ascending=False)[winner])}/{len(ma)}")
    print(f"개발-검증 순위상관 {ma['개발'].rank().corr(ma['검증'].rank()):.2f}")

    rng = np.random.default_rng(0)
    null = np.array([best_edge(sharpes(shuffled(df, rng), a.tax)) for _ in range(a.shuffles)])
    real = best_edge(table)
    print(f"1등이 보유를 앞선 폭: 실제 {real:+.2f}, 섞은 가격 중앙값 {np.median(null):+.2f}, "
          f"섞은 쪽이 더 큰 비율 p={(1 + (null >= real).sum()) / (1 + len(null)):.3f}")
