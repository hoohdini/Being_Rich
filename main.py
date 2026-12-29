"""전략 비교표 출력.  예: python main.py 069500 --tax 0"""
import argparse
import re
from datetime import date
from pathlib import Path

import pandas as pd

from backtest import compare
from strategies import STRATEGIES


def load(symbol, start):
    """일봉을 받아 data/에 하루 단위로 캐시한다."""
    path = Path(__file__).parent / "data" / f"{re.sub(r'[^0-9A-Za-z]+', '-', symbol)}_{start}_{date.today()}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import FinanceDataReader as fdr

    df = clean(fdr.DataReader(symbol, start))
    now = pd.Timestamp.now("Asia/Seoul")
    if now.hour < 16:  # 장중이나 마감 직후에는 오늘 값이 확정되지 않았다
        df = df[df.index < now.tz_localize(None).normalize()]
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path)
    return df


def clean(df):
    if df.empty:
        raise SystemExit("데이터가 비어 있습니다. 종목코드와 시작일을 확인하세요.")
    df = df[["Open", "Close"]].astype(float).sort_index().dropna()
    # 거래정지일은 시가가 0으로 올 수 있다. 그대로 두면 수익률이 무한대가 된다.
    df["Open"] = df["Open"].mask(df["Open"] <= 0, df["Close"])
    if (df <= 0).any().any() or df.index.has_duplicates:
        raise SystemExit("0 이하 가격이나 중복 날짜가 있습니다. 원본 데이터를 확인하세요.")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="전략 비교")
    p.add_argument("symbol", help="005930(삼성전자), 069500(KODEX 200), AAPL, BTC/KRW 등")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--split", default="2021-01-01", help="이 날짜부터 검증 구간")
    p.add_argument("--fee", type=float, default=0.00015, help="편도 수수료(증권사마다 다름)")
    p.add_argument("--tax", type=float, default=0.002, help="매도 거래세. 국내 상장 ETF와 코인은 0")
    p.add_argument("--slippage", type=float, default=0.0005, help="편도 슬리피지(가정값)")
    a = p.parse_args()

    df = load(a.symbol, a.start)
    table = compare(df, STRATEGIES, a.split, fee=a.fee, tax=a.tax, slippage=a.slippage)
    print(f"{a.symbol}  {df.index[0].date()} ~ {df.index[-1].date()}  ({len(df)}일)\n")
    print(table.round(3).to_string())
