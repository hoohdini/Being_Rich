import numpy as np
import pandas as pd
import pytest

from backtest import compare, metrics, run
from main import clean
from strategies import STRATEGIES


def random_walk(seed, days=2500):
    """추세도 예측 가능성도 없는 가격. 여기서 돈을 벌면 엔진이 새고 있는 것이다."""
    r = np.random.default_rng(seed).normal(0, 0.007, (days, 2))
    r -= 0.007**2 / 2  # 단순수익률의 기댓값을 0으로
    path = 100 * np.exp(r.ravel().cumsum()).reshape(days, 2)
    return pd.DataFrame(path, columns=["Open", "Close"], index=pd.bdate_range("2012-01-02", periods=days))


def test_체결시점과_비용():
    df = pd.DataFrame({"Open": [100, 110, 121, 121.0], "Close": [1, 1, 1, 1.0]}, index=pd.bdate_range("2024-01-01", periods=4))
    # 1일차 종가에 매수 결정 -> 2일차 시가(110) 체결, 2일차 종가에 매도 결정 -> 3일차 시가(121) 체결
    net = run(df, pd.Series([1, 0, 0, 0.0], index=df.index), fee=0.001, tax=0.002, slippage=0.0)
    assert net.tolist() == pytest.approx([0.0, 0.10 - 0.001, -0.003])


@pytest.mark.parametrize("name", STRATEGIES)
def test_미래_가격을_바꿔도_과거_포지션은_그대로(name):
    df = random_walk(0)
    changed = df.copy()
    changed.iloc[1500:] *= np.random.default_rng(1).uniform(0.5, 2, (1000, 2))
    pd.testing.assert_series_equal(STRATEGIES[name](df)[:1500], STRATEGIES[name](changed)[:1500])


def test_랜덤워크에서는_수익이_없다():
    free = dict(fee=0, tax=0, slippage=0)

    def t_stat(strategy):
        x = np.concatenate([run(df, strategy(df), **free) for df in map(random_walk, range(30))])
        return x.mean() / x.std() * np.sqrt(len(x))

    assert all(abs(t_stat(s)) < 3 for s in STRATEGIES.values())
    # 대조군: 내일 시가를 훔쳐보는 전략은 반드시 걸려야 한다
    assert t_stat(lambda df: (df["Open"].shift(-2) > df["Open"].shift(-1)).astype(float)) > 10


def test_지표():
    net = pd.Series([0.1, -0.5, 0.2], index=pd.to_datetime(["2023-01-01", "2023-07-01", "2024-01-01"]))
    assert metrics(net)["MDD"] == pytest.approx(-0.5)
    assert metrics(net)["CAGR"] == pytest.approx(0.66 ** (365.25 / 365) - 1)


def test_거래정지일_시가_0과_비교표():
    df = random_walk(3)
    df.iloc[10, 0] = 0
    table = compare(clean(df), STRATEGIES, "2019-01-01", fee=0.00015, tax=0.002, slippage=0.0005)
    assert table.shape[0] == 2 * len(STRATEGIES) and np.isfinite(table.astype(float)).all().all()


def test_비중이_틀어진_만큼도_매매비용이_붙는다():
    df = pd.DataFrame({"Open": [100, 100, 200, 200.0], "Close": [1, 1, 1, 1.0]}, index=pd.bdate_range("2024-01-01", periods=4))
    net = run(df, pd.Series(0.5, index=df.index), fee=0.01, tax=0.0, slippage=0.0)
    # 절반 보유 중 주가가 두 배 -> 비중 2/3 -> 절반으로 되돌리려고 1/6을 판다
    assert net.tolist() == pytest.approx([0.0, 0.5 - 0.005, -0.01 / 6])
