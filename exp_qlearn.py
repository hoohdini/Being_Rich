"""2단계 실험. 점수표 크기 2가지 × 사는 방법 2가지를 1단계(RRL), 그냥 보유와 비교한다.

python exp_qlearn.py fake    1단계와 똑같은 채점용 가짜 시장 40개씩
python exp_qlearn.py real    실제 시세. 2014~2020년을 네 번에 나눠, 매번 그 전까지만 배우고 채점 (2021년부터는 읽지 않는다)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import qlearn
import rrl
from backtest import metrics, run
from exp_info import FOLDS, START, SYMBOLS
from exp_ma_sweep import SPLIT
from exp_rrl import diff_ci, fake_market, save, sharpe
from main import load

HOW = {"전액": False, "덜 사기": True}  # 많이 출렁일 때 덜 살지
FILES = ("exp_qlearn.py", "qlearn.py")


def q_positions(tables, ret, size, less, first, last, tax):
    """first 앞까지 배우고 first~last의 비중을 돌려준다. (비중 (날짜, 시장), 점수표)"""
    k = np.stack([s[size].to_numpy() for s in tables], axis=1)
    w = np.stack([s["덜 사기"].to_numpy() if less else np.ones(len(s)) for s in tables], axis=1)
    q = qlearn.learn(k[: first - 2], w[: first - 2], ret[: first - 2], qlearn.SIZES[size], tax=tax)
    return (qlearn.choose(q, k[:last]) * w[:last])[first:last], q


def fake():
    before = pd.DataFrame(json.loads((Path(__file__).parent / "data" / "rrl_fake.json").read_text(encoding="utf-8"))["rows"])
    rows = []
    for world, trend in (("추세 있음", True), ("추세 없음", False)):
        frames = [fake_market(s, trend) for s in range(100, 140)]
        tables = [qlearn.situations(df)[qlearn.WARMUP :] for df in frames]
        ret = np.stack([rrl.next_return(df)[qlearn.WARMUP :].to_numpy() for df in frames], axis=1)
        index = tables[0].index
        first = index.searchsorted(pd.Timestamp(SPLIT))
        for how, less in HOW.items():
            held = {size: q_positions(tables, ret, size, less, first, len(index), 0.0)[0] for size in qlearn.SIZES}
            for i, df in enumerate(frames):
                old = before[(before.world == world) & (before.market == 100 + i)].iloc[0]
                w = tables[i]["덜 사기"] if less else pd.Series(1.0, index=index)
                full = lambda v: pd.Series(v, index=index[first:]).reindex(df.index, fill_value=0.0)
                rows.append({"world": world, "market": 100 + i, "how": how, "보유": sharpe(df, full(w[first:]), 0.0), "1단계": old["rrl"],
                             **{size: sharpe(df, full(held[size][:, i]), 0.0) for size in held}, "그냥 보유": old["hold"]})
    d = pd.DataFrame(rows)
    for (world, how), g in d.groupby(["world", "how"], sort=False):
        for name in ("보유", "작은 표", "큰 표", "1단계"):
            x = g[name] - g["그냥 보유"]
            print(f"{world} {how:4s} {name:4s} 그냥 보유 대비 {x.mean():+.2f} ± {1.96 * x.std() / len(x) ** 0.5:.2f}")
    save("q_fake", d, "가짜 시장 100~139. 1단계와 같은 시장", FILES)


def real():
    old = pd.DataFrame(json.loads((Path(__file__).parent / "data" / "rrl_info_pick.json").read_text(encoding="utf-8"))["rows"])
    rows, cells = [], []
    for code, (symbol, tax) in SYMBOLS.items():
        df = load(code, "2010-01-01")
        s = qlearn.situations(df)
        keep = (df.index >= START) & (df.index < SPLIT)
        df, s = df[keep], s[keep]
        assert s.notna().all().all()
        ret = rrl.next_return(df).to_numpy()[:, None]
        cut = df.index.searchsorted(pd.to_datetime(FOLDS))
        after = df.iloc[cut[0] :]
        hold = run(after, pd.Series(1.0, index=after.index), tax=tax)
        plans = {("보유", "전액"): np.ones(len(after)), ("보유", "덜 사기"): s["덜 사기"].to_numpy()[cut[0] :]}
        for size in qlearn.SIZES:
            for how, less in HOW.items():
                parts = [q_positions([s], ret, size, less, a, b, tax) for a, b in zip(cut, cut[1:])]
                plans[size, how] = np.concatenate([p[0][:, 0] for p in parts])
                if how == "전액":
                    q, k = parts[-1][1][0], s[size].to_numpy()[: cut[-2]]
                    past = pd.Series(ret[: len(k), 0] * 100).groupby(k).agg(["count", "mean", "sem"])  # 상황별 다음 하루 수익률(%)
                    cells += [{"symbol": symbol, "table": size, "situation": i, "days": int(past.loc[i, "count"]), "mean": past.loc[i, "mean"],
                               "sem": past.loc[i, "sem"], "clear": int(abs(past.loc[i, "mean"]) > 1.96 * past.loc[i, "sem"]),
                               "buy": float((q[i, 0, 1] - q[i, 0, 0]) * 100), "keep": float((q[i, 1, 1] - q[i, 1, 0]) * 100)} for i in range(len(q))]
        for (name, how), v in plans.items():
            net = run(after, pd.Series(v, index=after.index), tax=tax)
            lo, hi = diff_ci(net, hold)
            m = metrics(net)
            rows.append({"symbol": symbol, "name": name, "how": how, "sharpe": m["Sharpe"], "edge": m["Sharpe"] - metrics(hold)["Sharpe"], "lo": lo, "hi": hi,
                         "cagr": m["CAGR"], "vol": m["변동성"], "mdd": m["MDD"], "stocked": float((v > 0).mean()), "amount": float(v.mean()),
                         "trades": int((np.diff(v > 0) != 0).sum())})
        o = old[(old.symbol == symbol) & (old.set == "가격만") & (old.draw < 0)].iloc[0]
        rows.append({"symbol": symbol, "name": "1단계", "how": "전액", "sharpe": o["sharpe"], "edge": o["edge"], "lo": o["lo"], "hi": o["hi"]})
    d = pd.DataFrame(rows)
    print(d.round(2).to_string())
    print(pd.DataFrame(cells).round(3).to_string())
    save("q_real", d, "네이버 증권. 2014~2020년 순차 채점", FILES)
    save("q_cells", pd.DataFrame(cells), "2020년 채점에 쓴 점수표(2011-04~2019년 학습)", FILES)


if __name__ == "__main__":
    {"fake": fake, "real": real}[sys.argv[1]]()
