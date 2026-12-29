"""1단계 실험. 결과는 data/rrl_*.json에 저장된다.

python exp_rrl.py fake    추세를 심은 가짜 주가와 추세 없는 가짜 주가 (채점용 시장 40개씩)
python exp_rrl.py real    KODEX 200과 삼성전자. 2020년까지로 학습하고 2021년부터 채점
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import rrl
from backtest import metrics, run
from exp_ma_sweep import SPLIT
from main import load
from strategies import buy_and_hold, ma_cross

DAYS, SEEDS = 4150, 10
DAILY_VOL, DRIFT = 0.011, 0.08 / 250  # 연 변동성 약 17%, 연 8% 상승: 2010~2020년 KODEX 200과 비슷한 크기
HALF_LIFE, TREND_VOL = 20, 0.0025  # 심은 추세: 평균적으로 한 달쯤 이어지는, 실제보다 뚜렷한 추세


def fake_market(seed, trend):
    rng = np.random.default_rng(seed)
    keep = 0.5 ** (1 / HALF_LIFE)
    state = np.zeros(DAYS)
    for t in range(1, DAYS):
        state[t] = keep * state[t - 1] + rng.normal(0, TREND_VOL * (1 - keep**2) ** 0.5)
    mean = DRIFT + (state if trend else 0 * state)
    half = rng.normal(0, DAILY_VOL / 2**0.5, (DAYS, 2)) + mean[:, None] / 2 - DAILY_VOL**2 / 4
    path = 100 * np.exp(half.ravel().cumsum()).reshape(DAYS, 2)
    return pd.DataFrame(path, columns=["Open", "Close"], index=pd.bdate_range("2010-01-04", periods=DAYS))


def sharpe(df, position, tax, after=True):
    net = run(df, position, tax=tax)
    return metrics(net[net.index >= SPLIT] if after else net[net.index < SPLIT][rrl.WARMUP :])["Sharpe"]


def fake(seeds):
    rows = []
    for world, trend in (("추세 있음", True), ("추세 없음", False)):
        frames = [fake_market(s, trend) for s in seeds]
        learned, _, path = rrl.train(frames, SPLIT)
        for s, df, position in zip(seeds, frames, learned):
            rows.append({"world": world, "market": s, "hold": sharpe(df, buy_and_hold(df), 0.0), "ma": sharpe(df, ma_cross(df), 0.0),
                         "rrl": sharpe(df, position, 0.0), "rrl_train": sharpe(df, position, 0.0, after=False),
                         "hold_train": sharpe(df, buy_and_hold(df), 0.0, after=False)})
        print(world, "학습 곡선(목표 평균)", path.mean(1)[[0, 24, 49, 99, 199, 299]].round(2))
    return pd.DataFrame(rows)


def report(d):
    for world, g in d.groupby("world", sort=False):
        for name in ("rrl", "ma"):
            diff = g[name] - g["hold"]
            print(f"{world} {name:4s} 평균 Sharpe {g[name].mean():.2f} (보유 {g['hold'].mean():.2f}) 차이 {diff.mean():+.2f} "
                  f"± {1.96 * diff.std() / len(diff) ** 0.5:.2f}, 이긴 시장 {(diff > 0).sum()}/{len(diff)}")
        print(f"{world} 학습 구간에서는 {(g['rrl_train'] - g['hold_train']).mean():+.2f}")


def diff_ci(a, b, draws=4000, block=20):
    """같은 날짜끼리 묶은 블록 부트스트랩: Sharpe(a) - Sharpe(b)의 95% 구간."""
    x, n = np.column_stack([a, b]), len(a)
    start = np.random.default_rng(0).integers(0, n, (draws, n // block + 1))
    pick = x[((start[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]]
    sr = pick.mean(1) / pick.std(1) * 250**0.5
    return np.percentile(sr[:, 0] - sr[:, 1], [2.5, 97.5])


def real():
    summary, weights, curve = [], [], []
    for code, symbol, tax in (("069500", "KODEX 200", 0.0), ("005930", "삼성전자", 0.002)):
        df = load(code, "2010-01-01")
        learned, theta, path = rrl.train([df] * SEEDS, SPLIT, tax=tax)
        seeds = [sharpe(df, p, tax) for p in learned]
        # 시드 하나를 고르면 그것도 '1등 고르기'가 되므로, 10개의 비중을 평균해 전략 하나로 본다
        mean = sum(learned) / SEEDS
        net, hold = run(df, mean, tax=tax), run(df, buy_and_hold(df), tax=tax)
        after = net.index >= SPLIT
        lo, hi = diff_ci(net[after], hold[after])
        m, h = metrics(net[after]), metrics(hold[after])
        summary.append({"symbol": symbol, "sharpe": m["Sharpe"], "hold": h["Sharpe"], "lo": lo, "hi": hi, "cagr": m["CAGR"], "hold_cagr": h["CAGR"],
                        "mdd": m["MDD"], "hold_mdd": h["MDD"], "seed_min": min(seeds), "seed_max": max(seeds),
                        "train": sharpe(df, mean, tax, after=False), "hold_train": sharpe(df, buy_and_hold(df), tax, after=False),
                        "avg_position": mean[mean.index >= SPLIT].mean(), "turnover": mean[mean.index >= SPLIT].diff().abs().sum() / 6})
        weights += [{"symbol": symbol, "input": k, "weight": v, "sd": s} for k, v, s in
                    zip([*map(str, rrl.HORIZONS), "어제 비중", "절편"], theta.mean(0), theta.std(0))]
        week = pd.DataFrame({"position": mean, "rrl": (1 + net[after]).cumprod(), "hold": (1 + hold[after]).cumprod()})[SPLIT:].resample("W-FRI").last().dropna()
        curve += [{"date": d.strftime("%Y-%m-%d"), "symbol": symbol, **r} for d, r in week.to_dict("index").items()]
        print(symbol, "학습 목표", path[-1].round(2))
    return pd.DataFrame(summary), pd.DataFrame(weights), pd.DataFrame(curve)


def save(name, d, note):
    here = Path(__file__).parent
    meta = [{"label": f, "value": (here / f).read_text(encoding="utf-8"), "type": "code", "lang": "python"} for f in ("exp_rrl.py", "rrl.py")]
    rows = json.loads(d.round(4).to_json(orient="records", force_ascii=False))
    (here / "data" / f"rrl_{name}.json").write_text(json.dumps({"rows": rows, "meta": [*meta, {"label": "입력", "value": note}]}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "practice":  # 설정을 볼 때만 쓰는 시장. 채점용과 겹치지 않는다
        report(fake(range(10)))
    elif mode == "fake":
        d = fake(range(100, 140))
        report(d)
        save("fake", d, "직접 만든 가짜 주가, 시장 번호 100~139")
    elif mode == "real":
        names = ("real", "weights", "position")
        for name, d in zip(names, real()):
            save(name, d, "네이버 금융 일봉(FinanceDataReader)")
            print(d.round(3).to_string() if name != "position" else len(d))
