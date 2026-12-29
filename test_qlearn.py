import numpy as np
import pandas as pd

import qlearn
from test_backtest import random_walk


def test_손계산_연습과_같은_답이_나온다(monkeypatch):
    # 대시보드의 10일치 연습. 정답: 오르면 갖고, 내린 날엔 없으면 사지 않고 있으면 팔지 않는다
    monkeypatch.setattr(qlearn, "GAMMA", 0.5)
    move = np.array([2, 1, -1, 1.5, 1, -1, -2, -1, 1, 2])
    k = np.r_[1, (move > 0).astype(int)]  # solve는 첫 줄을 '어제'로만 쓴다
    q = qlearn.solve(k, np.ones(11), np.r_[0, move[1:], 0], 2, cost=0.3)
    np.testing.assert_allclose(q[1, 0], [0.10, 0.28], atol=0.01)
    np.testing.assert_allclose(q[0, 1], [-0.21, 0.03], atol=0.01)
    assert q.argmax(2).tolist() == [[0, 1], [1, 1]]


def test_배운_점수표가_정답과_맞는다():
    df = random_walk(0)
    s, ret = qlearn.situations(df)[qlearn.WARMUP :], (df["Open"].shift(-2) / df["Open"].shift(-1) - 1)[qlearn.WARMUP :]
    k, w, r = s["작은 표"].to_numpy()[:-2], s["덜 사기"].to_numpy()[:-2], ret.to_numpy()[:-2]
    learned = qlearn.learn(k[:, None], w[:, None], r[:, None], 2)[0]
    exact = qlearn.solve(k, w, r, 2)
    # 고르는 데 쓰이는 것은 두 선택의 점수 차이다
    np.testing.assert_allclose(np.diff(learned, axis=2), np.diff(exact, axis=2), atol=1e-4)


def test_상황은_미래_가격에_영향받지_않는다():
    df = random_walk(1)
    later = df.copy()
    later.iloc[1500:] *= 1.5
    pd.testing.assert_frame_equal(qlearn.situations(df)[:1500], qlearn.situations(later)[:1500])
