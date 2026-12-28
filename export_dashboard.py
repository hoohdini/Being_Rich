"""대시보드용 JSON 5개를 data/에 만든다.  예: python export_dashboard.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import metrics, run
from exp_ma_sweep import SPLIT, best_edge, sharpes, shuffled
from main import load
from strategies import STRATEGIES, ma_cross, time_series_momentum

SYMBOLS = {"069500": ("KODEX 200", 0.0), "005930": ("삼성전자", 0.002)}
LABEL = {"매수후보유": "그냥 보유", "이동평균교차": "이동평균", "시계열모멘텀": "모멘텀"}


def sharpe_diff_ci(nets, rng, draws=4000, block=20):
    """보유와의 Sharpe 차이, 같은 날짜끼리 묶은 블록 부트스트랩 95% 구간."""
    x, n = nets.to_numpy(), len(nets)
    start = rng.integers(0, n, (draws, n // block + 1))
    idx = ((start[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    per_year = n / ((nets.index[-1] - nets.index[0]).days / 365.25)
    sample = x[idx]
    sr = sample.mean(1) / sample.std(1) * per_year**0.5
    return np.percentile(sr - sr[:, [0]], [2.5, 97.5], axis=0)


def signals(df, first="2019-07-01", last="2021-06-30"):
    """두 전략이 언제 사고파는지 설명하는 그림용. hold_*는 그날 시가부터 들고 있는지."""
    close = df["Close"]
    d = pd.DataFrame({"open": df["Open"], "close": close, "ma20": close.rolling(20).mean(), "ma60": close.rolling(60).mean(),
                      "ago": close.shift(252), "hold_ma": ma_cross(df).shift(1), "hold_mom": time_series_momentum(df).shift(1)})
    return [{"date": t.strftime("%Y-%m-%d"), **row} for t, row in d[first:last].round(0).astype(int).to_dict("index").items()]


def write(name, rows, inputs):
    code = Path(__file__).read_text(encoding="utf-8")
    meta = [{"label": "export_dashboard.py", "value": code, "type": "code", "lang": "python"}, {"label": "입력", "value": inputs}]
    out = Path(__file__).parent / "data" / f"{name}.json"
    out.write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    curve, board, sweep, stats = [], [], [], []
    rng = np.random.default_rng(0)
    for code, (symbol, tax) in SYMBOLS.items():
        df = load(code, "2010-01-01")
        nets = pd.DataFrame({LABEL[k]: run(df, f(df), tax=tax) for k, f in STRATEGIES.items()})
        week = (1 + nets).cumprod().resample("W-FRI").last().dropna().round(4)
        curve += [{"date": d.strftime("%Y-%m-%d"), "symbol": symbol, **row} for d, row in week.to_dict("index").items()]

        dev, val = nets[nets.index < SPLIT], nets[nets.index >= SPLIT]
        ci = {"dev": sharpe_diff_ci(dev, rng), "val": sharpe_diff_ci(val, rng)}
        for i, name in enumerate(nets):
            row = {"id": f"{code}-{i}", "symbol": symbol, "name": name}
            for part, net in (("dev", dev), ("val", val)):
                m = metrics(net[name])
                row |= {f"{part}_sharpe": m["Sharpe"], f"{part}_cagr": m["CAGR"], f"{part}_mdd": m["MDD"],
                        f"{part}_lo": ci[part][0, i], f"{part}_hi": ci[part][1, i]}
            board.append({k: round(float(v), 4) if isinstance(v, float) else v for k, v in row.items()})

        t = sharpes(df, tax)
        ma = t.iloc[1:]
        win = ma["개발"].idxmax()
        for combo, r in t.iterrows():
            sweep.append({"id": f"{code}-{combo}", "symbol": symbol, "combo": combo, "dev": round(r["개발"], 4),
                          "val": round(r["검증"], 4), "kind": "보유" if combo == "보유" else "1등" if combo == win else "조합"})
        null_rng = np.random.default_rng(0)
        null = np.array([best_edge(sharpes(shuffled(df, null_rng), tax)) for _ in range(500)])
        stats.append({"symbol": symbol, "winner": win, "dev": round(ma.loc[win, "개발"], 4), "val": round(ma.loc[win, "검증"], 4),
                      "rank": int(ma["검증"].rank(ascending=False)[win]), "n": len(ma),
                      "corr": round(ma["개발"].rank().corr(ma["검증"].rank()), 4),
                      "p": round((1 + (null >= best_edge(t)).sum()) / (1 + len(null)), 4), "last": str(df.index[-1].date())})
    source = "네이버 금융 일봉(FinanceDataReader), 2010-01-04부터"
    for name, rows in (("curve", curve), ("board", board), ("sweep", sweep), ("stats", stats),
                       ("signals", signals(load("069500", "2010-01-01")))):
        write(name, rows, source)
        print(name, len(rows))
    print(pd.DataFrame(board).to_string(), "\n", pd.DataFrame(stats).to_string())
