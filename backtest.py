"""백테스트 엔진과 성과지표.

규칙은 하나: t일 종가까지 보고 정한 포지션은 t+1일 시가에 체결된다.
전략은 신호만 만들고, 하루 미루는 일은 여기서만 한다(전략 쪽에서 또 shift 하지 말 것).
"""
import numpy as np
import pandas as pd


def run(df, position, fee=0.00015, tax=0.002, slippage=0.0005):
    """비용 차감 후 일별 수익률. position은 목표 비중(0=현금, 1=전액 매수).

    fee, slippage는 매수·매도 양쪽, tax는 매도에만 붙는다.
    비중이 0과 1 사이면 가격이 움직인 만큼 비중이 틀어지므로, 목표로 되돌리는 매매에도 비용이 붙는다.
    """
    held = position.shift(1).fillna(0.0)
    ret = df["Open"].shift(-1) / df["Open"] - 1  # 오늘 시가 -> 내일 시가
    drifted = held * (1 + ret) / (1 + held * ret)  # 하루 지난 뒤의 실제 비중
    trade = held - drifted.shift(1).fillna(0.0)
    cost = trade.abs() * (fee + slippage) + (-trade).clip(lower=0) * tax
    return (held * ret - cost).iloc[:-1]  # 마지막 날은 다음 시가가 없다


def metrics(net):
    """일별 수익률 -> 성과지표. 무위험수익률은 0으로 둔다."""
    years = (net.index[-1] - net.index[0]).days / 365.25
    per_year = len(net) / years  # 주식 약 250, 코인 약 365
    equity = (1 + net).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    sd = net.std()
    daily_sr = net.mean() / sd if sd > 0 else 0.0
    return {
        "CAGR": equity.iloc[-1] ** (1 / years) - 1,
        "변동성": sd * np.sqrt(per_year),
        "Sharpe": daily_sr * np.sqrt(per_year),
        # iid 정규 가정의 근사 표준오차. 전략 하나의 불확실성이지, 두 전략 차이의 오차가 아니다.
        "Sharpe_SE": np.sqrt((1 + daily_sr**2 / 2) / len(net) * per_year),
        "MDD": (equity / peak - 1).min(),
    }


def compare(df, strategies, split, **costs):
    """전략별 성과를 split 이전(개발)과 이후(검증)로 나눠 표로 만든다."""
    rows = {}
    for name, strategy in strategies.items():
        position = strategy(df)
        net = run(df, position, **costs)
        turnover = position.shift(1).fillna(0.0).diff().abs()
        for label, part in (("개발", net[: pd.Timestamp(split) - pd.Timedelta(days=1)]), ("검증", net[split:])):
            if len(part) < 60:
                raise ValueError(f"{label} 구간이 {len(part)}일뿐입니다. start나 split을 조정하세요.")
            rows[(label, name)] = metrics(part) | {"매매횟수": int((turnover[part.index] > 0).sum())}
    return pd.DataFrame(rows).T.sort_index(level=0, sort_remaining=False)
