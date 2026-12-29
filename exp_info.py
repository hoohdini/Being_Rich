"""새 정보가 도움이 되는지 보는 실험. 학습 설정은 1단계(rrl.py) 그대로다.

python exp_info.py    2020년까지의 자료만으로 정보 묶음을 비교한다 (2021년부터는 채점하지 않는다)

대조군이 둘 있다. 날짜를 어긋나게 한 가짜 정보(도움이 되면 안 됨)와, 다음 수익률을 흐릿하게 섞은
정답 힌트(도움이 되어야 함). 힌트를 못 알아채는 실험이라면 "새 정보가 소용없다"는 결론도 못 믿는다.
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

import rrl
from backtest import metrics, run
from exp_ma_sweep import SPLIT
from exp_rrl import diff_ci, save
from info import GROUPS, extra_features
from main import load
from strategies import buy_and_hold

START = "2011-04-01"  # 모든 자료가 갖춰지는 때
FOLDS = ["2014-01-01", "2016-01-01", "2018-01-01", "2020-01-01", SPLIT]  # 앞까지 배우고, 다음 칸까지 채점
SYMBOLS = {"069500": ("KODEX 200", 0.0), "005930": ("삼성전자", 0.002)}
SETS = {"가격만": [], **{k: [k] for k in GROUPS}, "전부": list(GROUPS)}
DRAWS = 30
# 이름 -> (며칠 뒤까지의 수익률을 알려주는지, 그 수익률과의 상관)
HINTS = {f"{d}일 힌트 {c:.0%}": (d, c) for d in (1, 20) for c in (0.1, 0.2, 0.3, 0.4)}
HINT_DRAWS = 10


def table(code, end=None):
    """(가격표, 특징표). 특징은 가격 4개 뒤에 새 정보 12개."""
    df = load(code, "2010-01-01")
    x = pd.concat([rrl.features(df), extra_features(code, df.index)], axis=1)
    keep = (df.index >= START) & (df.index < (end or "2100"))
    return df[keep], x[keep]


def masked(x, groups):
    """쓰지 않는 정보는 0으로 둔다. 0인 입력은 비중에 아무 영향이 없다."""
    use = list(x.columns[:4]) + [c for g in groups for c in GROUPS[g]]
    return x.to_numpy() * x.columns.isin(use)


def shifted(x, offset):
    """새 정보만 통째로 밀어 날짜를 어긋나게 한다. 값과 흐름은 진짜 같지만 그날과는 상관이 없다."""
    out = x.copy()
    out.iloc[:, 4:] = np.roll(x.iloc[:, 4:].to_numpy(), offset, axis=0)
    return out


def hinted(x, ret, hint, seed):
    """새 정보 자리에 앞으로의 수익률과 상관이 corr인 값 하나만 넣는다. 실제로는 구할 수 없는 정보다."""
    days, corr = hint
    z = lambda v: ((v - v.mean()) / v.std()).clip(-3, 3).to_numpy()
    ahead = pd.Series(np.nan_to_num(ret))[::-1].rolling(days, 1).sum()[::-1]
    noise = pd.Series(np.random.default_rng(seed).normal(size=len(x))).rolling(days, 1).sum()  # 힌트만큼 천천히 변하는 잡음
    out = x.to_numpy().copy()
    out[:, 4:] = 0
    out[:, 4] = corr * z(ahead) + (1 - corr**2) ** 0.5 * z(noise)
    return out


def one_fold(job):
    x, ret, tax, first, last = job
    theta, path = rrl.fit(x[: first - 2], ret[: first - 2], tax=tax)
    return rrl.positions(theta, x[:last])[first:last], path[-1]


def pick():
    data = {code: table(code, SPLIT) for code in SYMBOLS}
    days = len(data["069500"][0])
    offsets = np.random.default_rng(0).integers(250, days - 250, DRAWS)
    runs = [(code, name, draw) for draw in range(-1, DRAWS) for code in SYMBOLS for name in SETS if draw < 0 or name != "가격만"]
    hints = [(code, name, draw) for draw in range(HINT_DRAWS) for code in SYMBOLS for name in HINTS]
    xs = {(c, d): data[c][1] if d < 0 else shifted(data[c][1], offsets[d]) for c in SYMBOLS for d in range(-1, DRAWS)}
    nexts = {c: rrl.next_return(data[c][0]).to_numpy() for c in SYMBOLS}
    x = np.stack([masked(xs[c, d], SETS[n]) for c, n, d in runs] + [hinted(data[c][1], nexts[c], HINTS[n], d) for c, n, d in hints], axis=1)
    runs += hints
    ret = np.stack([nexts[c] for c, _, _ in runs], axis=1)
    tax = np.array([SYMBOLS[c][1] for c, _, _ in runs])
    cut = data["069500"][0].index.searchsorted(pd.to_datetime(FOLDS))
    with Pool(2) as pool:
        parts = pool.map(one_fold, [(x, ret, tax, a, b) for a, b in zip(cut, cut[1:])], chunksize=1)
    held, goal = np.vstack([p[0] for p in parts]), np.mean([p[1] for p in parts], axis=0)

    rows, nets = [], {}
    for i, (code, name, draw) in enumerate(runs):
        df = data[code][0].iloc[cut[0] :]
        net = run(df, pd.Series(held[:, i], index=df.index), tax=SYMBOLS[code][1])
        hold = run(df, buy_and_hold(df), tax=SYMBOLS[code][1])
        rows.append({"symbol": SYMBOLS[code][0], "set": name, "draw": draw, "train": goal[i], "sharpe": metrics(net)["Sharpe"], "hold": metrics(hold)["Sharpe"]})
        if draw < 0:
            rows[-1] |= dict(zip(("lo", "hi"), diff_ci(net, hold)))
            nets[code, name] = net
    d = pd.DataFrame(rows)
    d["edge"] = d["sharpe"] - d["hold"]
    hint = d[d.set.isin(HINTS)]
    real, fake = d[d.draw < 0], d[(d.draw >= 0) & ~d.set.isin(HINTS)]
    order = list(SETS)
    mean = real.groupby("set")[["train", "edge"]].mean().loc[order]
    base = mean.loc["가격만", "edge"]
    mean["더해진 것"] = mean["edge"] - base
    mean["가짜일 때"] = fake.groupby("set")["edge"].mean() - base
    mean["가짜의 학습점수"] = fake.groupby("set")["train"].mean()
    best = mean["edge"].idxmax()
    null = (fake.groupby(["draw", "set"])["edge"].mean() - base).groupby("draw").max()
    top = mean["더해진 것"].drop("가격만").max()
    print(real.pivot(index="set", columns="symbol", values=["edge", "lo", "hi"]).loc[order].round(2).to_string(), "\n")
    print(mean.round(2).to_string())
    print(f"\n1등: {best}. 새 정보 중 가장 큰 도움 {top:+.2f}, 가짜 정보 7묶음 중 1등의 도움: 중앙값 {null.median():+.2f}, "
          f"95% 지점 {null.quantile(0.95):+.2f}, p={(1 + (null >= top).sum()) / (1 + DRAWS):.2f}")
    print("\n정답 힌트가 더해준 것(평균, 10번 중 가짜 정보의 95% 지점을 넘은 횟수)")
    gain = hint.groupby(["set", "draw"])["edge"].mean() - base
    print(pd.DataFrame({"더해진 것": gain.groupby("set").mean().round(2), "보유 대비": (gain.groupby("set").mean() + base).round(2),
                        "알아챈 횟수": (gain > null.quantile(0.95)).groupby("set").sum()}).loc[list(HINTS)].to_string())
    note = "네이버 증권. 2014~2020년을 네 번에 나눠 채점. draw -1은 진짜, 0 이상은 날짜를 어긋나게 한 가짜 정보"
    save("info_pick", d.drop(columns=["lo", "hi"]).join(d[["lo", "hi"]]), note, ("exp_info.py", "info.py", "rrl.py"))


if __name__ == "__main__":
    pick()
