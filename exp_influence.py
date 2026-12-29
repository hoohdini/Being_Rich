"""정보가 주가에 '영향을 주는지'와 '다음 수익률을 미리 알려주는지'를 따로 잰다.  python exp_influence.py

같이 움직인 정도: 정보가 나온 바로 그 시간대의 수익률과의 상관
그 뒤를 알려준 정도: 정보를 보고 살 수 있는 가장 빠른 시가부터 하루 동안의 수익률과의 상관
2020년까지의 자료만 쓴다.
"""
import numpy as np
import pandas as pd

from exp_info import START, SYMBOLS
from exp_ma_sweep import SPLIT
from exp_rrl import save
from info import cached, known_before
from main import load


def table(code):
    df = load(code, "2010-01-01")
    own, close, open_ = cached(code, None), df["Close"], df["Open"]
    day = close.pct_change()  # 어제 종가 -> 오늘 종가
    gap = open_ / close.shift() - 1  # 어제 종가 -> 오늘 시가 (밤사이 소식이 반영되는 때)
    today, later = open_.shift(-1) / open_ - 1, open_.shift(-2) / open_.shift(-1) - 1  # 오늘 시가부터 하루, 내일 시가부터 하루
    same_day = lambda name, col="closePrice": np.log(cached(name, None)[col].replace(0, np.nan)).diff().reindex(df.index)
    overnight = lambda name: pd.Series(known_before(np.log(cached(name, None)["closePrice"]).diff(), df.index), index=df.index)
    # 한국 장이 열리기 전에 끝난 미국 장은 오늘 시가에, 낮에 나온 정보는 내일 시가에 처음 살 수 있다
    pairs = {
        "미국 증시": (overnight("SPX"), gap, today),
        "공포지수": (overnight("VIX"), gap, today),
        "환율": (same_day("USDKRW"), day, later),
        "금리": (-same_day("BOND"), day, later),  # 국채 가격이 내리면 금리가 오른 것
        "외국인": (own["foreignRetentionRate"].replace(0, np.nan).diff().reindex(df.index), day, later),
        "거래량": (same_day(code, "accumulatedTradingVolume"), day, later),
    }
    rows = []
    for name, (info, now, after) in pairs.items():
        d = pd.DataFrame({"info": info, "now": now, "after": after})[START:SPLIT].iloc[:-3].replace([np.inf, -np.inf], np.nan).dropna()
        d["info"] = d["info"].clip(*d["info"].quantile([0.005, 0.995]))
        rows.append({"name": name, "now": d["info"].corr(d["now"]), "after": d["info"].corr(d["after"]), "days": len(d)})
    # 수익률의 방향이 아니라 '출렁임의 크기'는 미리 알 수 있을까? 공포지수와 앞으로 20일 변동성
    vix = pd.Series(known_before(np.log(cached("VIX", None)["closePrice"]), df.index), index=df.index)
    ahead = np.log(day.rolling(20).std().shift(-20))
    return pd.DataFrame(rows).assign(risk=pd.concat([vix, ahead], axis=1)[START:SPLIT].iloc[:-20].dropna().corr().iloc[0, 1])


if __name__ == "__main__":
    out = pd.concat([table(c).assign(symbol=s) for c, (s, _) in SYMBOLS.items()])
    print(out.round(3).to_string(), "\n운만으로 나올 수 있는 폭(95%): ±", round(1.96 / out["days"].min() ** 0.5, 3))
    save("influence", out, "네이버 증권. 2011-04부터 2020년까지", ("exp_influence.py", "info.py"))
