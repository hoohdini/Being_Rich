"""2단계: 표로 하는 Q-learning.

매일 장이 끝나면 내일을 주식과 함께 보낼지(1) 없이 보낼지(0) 정한다.
점수표 Q[시장 상황, 지금 주식이 있는지, 선택]을 이렇게 고친다.

    목표 = 이번에 번 것 + GAMMA × 다음 상황의 높은 점수
    Q   += (목표 - Q) / (1 + 그 칸을 본 횟수^0.7)

배열 모양은 (날짜 T, 시장 B). 여러 시장을 한꺼번에 배운다.
"""
import numpy as np
import pandas as pd

GAMMA = 0.9
PASSES = 100  # 학습 기간을 처음부터 끝까지 되풀이하는 횟수
WARMUP = 270  # 최근 20일 변동성을 지난 250일과 비교하는 데 필요한 날수
SIZES = {"작은 표": 2, "큰 표": 16}  # 시장 상황의 수. 주식 유무까지 치면 두 배


def situations(df):
    """날짜별 상황 번호와 살 비중. t일 종가까지만 쓴다."""
    log = np.log(df["Close"])
    vol = log.diff().rolling(20).std()
    usual = vol.rolling(250).median()
    up = [(log.diff(d) > 0).astype(int) for d in (1, 20, 60)]
    return pd.DataFrame({
        "작은 표": up[0],  # 오늘 올랐나
        "큰 표": up[0] + 2 * up[1] + 4 * up[2] + 8 * (vol > usual).astype(int),  # 하루, 한 달, 석 달 방향과 출렁임
        "덜 사기": (usual / vol).clip(upper=1.0),  # 평소보다 두 배 출렁이면 절반만 산다
    })


def reward(a, h, w, w_before, ret, cost, tax):
    trade = a * w - h * w_before
    return a * w * ret - np.where(trade > 0, cost, -(cost + tax)) * trade


def learn(k, w, ret, n, cost=0.00065, tax=0.0, passes=PASSES):
    """점수표를 채운다. k, w, ret는 (T, B). 돌려주는 Q는 (B, n, 2, 2).

    주가는 내가 사든 말든 똑같이 움직인다. 그래서 하루가 지나면 고른 선택뿐 아니라
    고르지 않은 선택과, 주식이 있었을 때와 없었을 때까지 네 칸을 한꺼번에 고친다.
    """
    b = np.arange(k.shape[1])
    q, seen = np.zeros((len(b), n, 2, 2)), np.zeros((len(b), n))
    h, a = (v[None] for v in np.meshgrid([0, 1], [0, 1], indexing="ij"))
    each = lambda v: np.broadcast_to(v, len(b))[:, None, None]
    for _ in range(passes):
        for t in range(1, len(k) - 1):
            best = q[b, k[t + 1]].max(2)[:, None, :]  # 내일 주식이 없을 때와 있을 때, 그다음 최고 점수
            goal = reward(a, h, each(w[t]), each(w[t - 1]), each(ret[t]), cost, each(tax)) + GAMMA * best
            seen[b, k[t]] += 1
            q[b, k[t]] += (goal - q[b, k[t]]) / (1 + each(seen[b, k[t]]) ** 0.7)
    return q


def solve(k, w, ret, n, cost=0.00065, tax=0.0, rounds=400):
    """같은 자료의 정답. 칸마다 목표의 평균을 직접 구해 되풀이한다. learn이 맞는지 확인하는 용도."""
    now, nxt, q = k[1:-1], k[2:], np.zeros((n, 2, 2))
    count = np.maximum(np.bincount(now, minlength=n), 1)
    for _ in range(rounds):
        q = np.stack([[np.bincount(now, reward(a, h, w[1:-1], w[:-2], ret[1:-1], cost, tax) + GAMMA * q[nxt, a].max(1), n) / count
                       for a in (0, 1)] for h in (0, 1)]).transpose(2, 0, 1)
    return q


def choose(q, k):
    """배운 점수표대로 고른 결과 (T, B)."""
    h, b, out = np.zeros(k.shape[1], int), np.arange(k.shape[1]), np.empty(k.shape, int)
    for t in range(len(k)):
        h = q[b, k[t], h].argmax(1)
        out[t] = h
    return out
