"""2011년 3월 31일의 코스피 200 종목을 그대로 끝까지 따라가는 자료.

지금 살아남은 종목만 모으면 망한 회사가 빠져 성적이 부풀려진다(생존 편향). 그래서 채점을 시작하기 직전의
명단을 쓴다. 27개 종목은 나중에 상장폐지되거나 합병되는데, 마지막 거래일까지의 손실이 그대로 들어간다.
명단 출처: 나무위키 KOSPI200 문서 r4 판. 종목코드는 상장폐지일을 알려진 시점과 맞춰 확인했다.
"""
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import qlearn
from info import get

HERE = Path(__file__).parent


def names():
    return pd.read_csv(HERE / "universe_2011.csv", dtype=str).set_index("code")["name"]


def load():
    """(시가, 종가, 거래 가능 여부). 날짜 × 종목."""
    path = HERE / "data" / f"panel_{date.today()}.csv.gz"
    if not path.exists():
        rows = []
        for code in names().index:
            rows += [(code, r["localDate"], r["openPrice"], r["closePrice"], r["accumulatedTradingVolume"]) for r in
                     get(f"chart/domestic/item/{code}/day", startDateTime="200901010000", endDateTime="202612280000")]
            time.sleep(0.15)
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows, columns=["code", "date", "open", "close", "volume"]).to_csv(path, index=False)
    d = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"])
    open_, close, volume = (d.pivot(index="date", columns="code", values=c).astype(float) for c in ("open", "close", "volume"))
    trading = (volume > 0) & (open_ > 0)
    return open_.where(open_ > 0, close), close, trading


def build(open_, close, trading, start, end):
    """날짜 × 종목 배열들. 모든 줄 t는 't일 저녁의 결정' 기준이다.

    k    시장 상황 16가지(qlearn의 큰 표). 자료가 모자라거나 내일 상장되어 있지 않으면 -1
    ret  내일 시가부터 모레 시가까지의 수익률. 내일이 마지막 거래일이면 내일 종가에 판 것으로 친다
    can  내일 실제로 거래할 수 있는지(거래정지면 사지도 팔지도 못한다)
    """
    k = pd.DataFrame({c: qlearn.situations(pd.DataFrame({"Close": close[c].dropna()}))[["큰 표", "덜 사기"]].dropna()["큰 표"] for c in close}).reindex(close.index)
    tomorrow = open_.shift(-1)
    ret = open_.shift(-2).fillna(close.shift(-1)) / tomorrow - 1
    keep = (close.index >= start) & (close.index < end)
    listed = k.notna() & tomorrow.notna() & ret.notna()
    return (close.index[keep], k.where(listed, -1)[keep].astype(int).to_numpy(), ret.where(listed, 0.0)[keep].to_numpy(),
            trading.shift(-1, fill_value=False)[keep].to_numpy())


def excess(k, ret):
    """그날 모든 종목 평균보다 얼마나 더 벌었는지."""
    on = k >= 0
    return np.where(on, ret - (ret * on).sum(1, keepdims=True) / np.maximum(on.sum(1, keepdims=True), 1), 0.0)


def by_situation(k, ret, n=16):
    """상황별 평균 수익률과 표준오차.

    같은 날의 종목들은 함께 움직인다. 200개를 따로따로인 자료로 세면 오차가 터무니없이 작아지므로,
    하루를 한 덩어리로 묶어 오차를 구한다(날짜 군집 표준오차).
    """
    rows = []
    for s in range(n):
        on = k == s
        count, mean = on.sum(), ret[on].mean()
        wrong = ret[on].std() / count**0.5
        sem = ((np.where(on, ret - mean, 0).sum(1) ** 2).sum()) ** 0.5 / count
        rows.append({"situation": s, "count": int(count), "days": int(on.any(1).sum()), "mean": mean, "sem": sem, "naive": wrong})
    return pd.DataFrame(rows)


def shared_table(k, ret, can, cost, tax, n=16, rounds=400):
    """모든 종목이 함께 채운 점수표 하나 (상황, 주식 유무, 선택). qlearn.solve를 여러 종목으로 넓힌 것."""
    now, nxt, r = k[:-1], k[1:], ret[:-1]
    on = (now >= 0) & (nxt >= 0) & can[:-1]
    now, nxt, r = now[on], nxt[on], r[on]
    count = np.maximum(np.bincount(now, minlength=n), 1)
    gain = np.bincount(now, r, n) / count
    move = np.bincount(now * n + nxt, minlength=n * n).reshape(n, n) / count[:, None]
    fee = np.array([[0, cost], [cost + tax, 0]])  # fee[지금 있음, 내일 있음]
    q = np.zeros((n, 2, 2))
    for _ in range(rounds):
        q = gain[:, None, None] * np.array([0, 1]) - fee + qlearn.GAMMA * (move @ q.max(2))[:, None, :]
    return q


def follow(q, k, can):
    """점수표대로 고른 보유 여부 (날짜, 종목). 거래정지면 그대로 두고, 상장폐지되면 0."""
    held, out = np.zeros(k.shape[1], int), np.zeros(k.shape, int)
    for t in range(len(k)):
        on = k[t] >= 0
        want = np.where(on, q[k[t], held].argmax(1), 0)
        held = np.where(on & ~can[t], held, want)
        out[t] = held
    return out


def portfolio(weight, ret, cost, tax):
    """비중(날짜, 종목)으로 굴린 하루 수익률. 비중이 바뀐 만큼 비용을 낸다."""
    before = np.vstack([np.zeros(weight.shape[1]), weight[:-1]])
    trade = weight - before
    return (weight * ret).sum(1) - np.where(trade > 0, trade * cost, -trade * (cost + tax)).sum(1)
