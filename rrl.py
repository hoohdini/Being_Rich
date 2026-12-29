"""1단계: Moody & Saffell (1998)의 순환 강화학습(RRL)을 주식/현금 비중 문제로 옮긴 것.

    비중[t] = sigmoid(w · 특징[t] + u · 비중[t-1] + b)
    손익[t] = 비중[t] · 다음 수익률[t] - 비용(|비중[t] - 비중[t-1]|)
    목표    = 연율 Sharpe(손익) - DECAY · |w, u|²      <- 이 값을 기울기로 끌어올린다

주가를 예측하는 단계가 없다. 점수를 파라미터로 바로 미분한다.
논문과 다른 점: 숏 없이 0~1 비중, 거시지표 없이 가격 특징 4개, 한 번만 학습(논문은 창을 옮겨가며 재학습).

배열 모양은 (날짜 T, 시장이나 시드 B, 파라미터 P). 여러 시장을 한꺼번에 학습하려고 B를 둔다.
"""
import numpy as np
import pandas as pd

HORIZONS = (1, 5, 20, 60)  # 하루, 한 주, 한 달, 석 달 수익률
VOL_DAYS = 60
WARMUP = max(HORIZONS) + 1
DECAY = 0.01  # 논문의 가중치 감쇠와 같은 값
STEPS, RATE = 300, 0.03


def features(df):
    """과거 수익률을 최근 변동성으로 나눈 값. t일 종가까지만 쓴다."""
    log = np.log(df["Close"])
    vol = log.diff().rolling(VOL_DAYS).std()
    return pd.DataFrame({h: (log.diff(h) / (vol * h**0.5)).clip(-3, 3) for h in HORIZONS})


def next_return(df):
    """t일에 정한 비중이 버는 수익률: t+1일 시가 -> t+2일 시가. backtest.run과 같은 규칙."""
    return df["Open"].shift(-2) / df["Open"].shift(-1) - 1


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def positions(theta, x):
    """theta (B, P+2), x (T, B, P) -> 비중 (T, B). theta의 마지막 둘은 u와 b."""
    held, out = np.zeros(x.shape[1]), np.empty(x.shape[:2])
    for t in range(len(x)):
        held = sigmoid((theta[:, :-2] * x[t]).sum(1) + theta[:, -2] * held + theta[:, -1])
        out[t] = held
    return out


def score_and_grad(theta, x, ret, cost, tax):
    """목표값 (B,)과 기울기 (B, P+2). d비중/d파라미터를 날짜 순서대로 이어서 계산한다."""
    T, B, _ = x.shape
    held, d_held = np.zeros(B), np.zeros_like(theta)
    f, df = np.empty((T + 1, B)), np.empty((T + 1, *theta.shape))
    f[0], df[0] = held, d_held
    inputs = np.ones_like(theta)
    for t in range(T):
        inputs[:, :-2], inputs[:, -2] = x[t], held
        new = sigmoid((theta * inputs).sum(1))
        # 어제 비중을 거쳐 오는 영향까지 더한다. 이 항이 '순환'이다.
        d_held = (new * (1 - new))[:, None] * (inputs + theta[:, -2:-1] * d_held)
        held = new
        f[t + 1], df[t + 1] = held, d_held
    trade = np.diff(f, axis=0)
    slope = np.where(trade > 0, cost, -(cost + tax))  # 살 때는 cost, 팔 때는 cost + tax
    reward = f[1:] * ret - slope * trade
    mean, sd = reward.mean(0), reward.std(0)
    d_score = (1 / sd - mean * (reward - mean) / sd**3) / T * 250**0.5
    grad = np.einsum("tb,tbp->bp", d_score * ret, df[1:]) - np.einsum("tb,tbp->bp", d_score * slope, np.diff(df, axis=0))
    decay = theta.copy()
    decay[:, -1] = 0  # 절편은 줄이지 않는다
    return mean / sd * 250**0.5 - DECAY * (decay**2).sum(1), grad - 2 * DECAY * decay


def fit(x, ret, seed=0, cost=0.00065, tax=0.0, steps=STEPS):
    """무작위로 시작해 Adam으로 목표를 끌어올린다. (theta, 단계별 목표값)"""
    theta = np.random.default_rng(seed).normal(0, 0.3, (x.shape[1], x.shape[2] + 2))
    m, v, path = np.zeros_like(theta), np.zeros_like(theta), []
    for i in range(1, steps + 1):
        score, g = score_and_grad(theta, x, ret, cost, tax)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g**2
        theta = theta + RATE * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8)
        path.append(score)
    return theta, np.array(path)


def train(frames, until, seed=0, cost=0.00065, tax=0.0):
    """가격표 여러 개를 until 직전까지로 학습하고, 전체 기간의 비중을 돌려준다. (비중 목록, theta, 학습 곡선)"""
    x = np.stack([features(df).to_numpy() for df in frames], axis=1)
    ret = np.stack([next_return(df).to_numpy() for df in frames], axis=1)
    # 학습 마지막 날의 손익은 이틀 뒤 시가로 정해지므로, 그 시가가 검증 구간에 닿지 않게 이틀 덜 쓴다
    last = (frames[0].index < until).sum() - 2
    theta, path = fit(x[WARMUP:last], ret[WARMUP:last], seed, cost, tax)
    held = np.vstack([np.zeros((WARMUP, len(frames))), positions(theta, x[WARMUP:])])
    return [pd.Series(held[:, i], index=df.index) for i, df in enumerate(frames)], theta, path
