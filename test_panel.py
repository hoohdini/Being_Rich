import numpy as np
import pandas as pd

import panel
import qlearn


def test_종목이_하나면_qlearn의_정답과_같다():
    rng = np.random.default_rng(0)
    k, ret = rng.integers(16, size=3000), rng.normal(0, 0.01, 3000)
    ours = panel.shared_table(k[:, None], ret[:, None], np.ones((3000, 1), bool), 0.001, 0.002)
    np.testing.assert_allclose(ours, qlearn.solve(np.r_[0, k], np.ones(3001), np.r_[0, ret], 16, cost=0.001, tax=0.002), atol=1e-10)


def test_함께_움직이는_종목은_오차를_크게_본다():
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.01, (2000, 1))
    k = np.zeros((2000, 50), int)
    same = panel.by_situation(k, np.repeat(common, 50, 1), 1).iloc[0]
    apart = panel.by_situation(k, rng.normal(0, 0.01, (2000, 50)), 1).iloc[0]
    assert abs(same["sem"] / same["naive"] - 50**0.5) < 0.1  # 똑같이 움직이는 50종목은 한 종목 값어치
    assert abs(apart["sem"] / apart["naive"] - 1) < 0.1


def test_상장폐지_손실과_거래정지():
    days = pd.bdate_range("2024-01-01", periods=5)
    open_ = pd.DataFrame({"A": [10, 10, 10, 2, np.nan]}, index=days)
    close = pd.DataFrame({"A": [10, 10, 10, 1, np.nan]}, index=days)
    ret = open_.shift(-2).fillna(close.shift(-1)) / open_.shift(-1) - 1
    assert ret["A"][:3].tolist() == [0.0, -0.8, -0.5]  # 정지 뒤 폭락과 마지막 날 종가까지 손실로 잡힌다
    q = np.zeros((16, 2, 2))
    q[0, :, 1], q[1, :, 0] = 1, 1  # 상황 0이면 산다, 1이면 판다
    k, can = np.array([[0], [1], [1], [-1]]), np.array([[True], [False], [True], [True]])
    assert panel.follow(q, k, can)[:, 0].tolist() == [1, 1, 0, 0]  # 둘째 날은 팔고 싶어도 못 판다


def test_결정은_미래_가격에_영향받지_않는다():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2010-01-01", periods=700)
    close = pd.DataFrame(100 * np.exp(rng.normal(0, 0.01, (700, 3)).cumsum(0)), index=days, columns=list("ABC"))
    later = close.copy()
    later.iloc[600:] *= 2
    on = pd.DataFrame(True, index=days, columns=close.columns)
    a, b = (panel.build(c, c, on, "2010", "2030")[1] for c in (close, later))
    np.testing.assert_array_equal(a[:600], b[:600])
