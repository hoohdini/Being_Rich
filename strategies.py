"""전략 = 가격표를 받아 날짜별 목표 비중(0~1)을 돌려주는 함수.

t일 값은 t일 종가까지의 정보만 써야 한다. 새 전략은 함수를 만들고 STRATEGIES에 한 줄 추가하면
비교표와 미래참조 테스트에 자동으로 들어간다. RL 에이전트도 같은 모양으로 붙인다.
"""
import pandas as pd


def buy_and_hold(df):
    return pd.Series(1.0, index=df.index)


def ma_cross(df, fast=20, slow=60):
    """단기 이동평균이 장기 이동평균 위에 있으면 보유."""
    close = df["Close"]
    return (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float)


def time_series_momentum(df, lookback=252):
    """약 1년 전보다 올랐으면 보유. Moskowitz et al. (2012)를 현물용(매수/현금)으로 단순화."""
    close = df["Close"]
    return (close > close.shift(lookback)).astype(float)


STRATEGIES = {
    "매수후보유": buy_and_hold,
    "이동평균교차": ma_cross,
    "시계열모멘텀": time_series_momentum,
}
