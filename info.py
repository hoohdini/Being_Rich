"""가격 말고 다른 정보: 거래량, 외국인 보유율, 환율, 금리, 미국 증시, 공포지수. 모두 네이버 증권에서 받는다.

시점 규칙: 한국 날짜 t의 결정에는 날짜가 t보다 앞선 외부 자료만 쓴다.
미국 t-1일 장은 한국 t일 새벽에 끝나므로 이미 나온 값이고, 환율·금리·외국인 보유율은 장 마감 뒤에
확정되므로 하루 늦춘다. 그 종목의 거래량만 종가처럼 당일 값을 쓴다.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://api.stock.naver.com/"
CHART = {"SPX": "chart/foreign/index/.INX/day", "VIX": "chart/foreign/index/.VIX/day"}
# 국고채 금리 자체는 2023년 말부터만 제공돼서, 2009년부터 거래된 KODEX 국고채3년 가격으로 대신한다(금리가 오르면 내린다)
CHART["BOND"] = "chart/domestic/item/114260/day"
PAGED = {"USDKRW": "marketindex/exchange/FX_USDKRW/prices"}
SPLITS = {"005930": ("2018-05-04", 50)}  # 네이버 거래량에는 액면분할이 반영돼 있지 않다

# 정보 묶음 이름 -> 열 이름. 결과를 보기 전에 정했다.
GROUPS = {
    "거래량": ["volume_5_60", "volume_1_20"],
    "외국인": ["foreign_5", "foreign_20"],
    "환율": ["usdkrw_5", "usdkrw_20"],
    "금리": ["bond_5", "bond_20"],
    "미국 증시": ["spx_1", "spx_20"],
    "공포지수": ["vix_level", "vix_5"],
}


def get(path, **params):
    r = requests.get(API + path, params=params, timeout=30, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://m.stock.naver.com/"})
    r.raise_for_status()
    return r.json()


def cached(name, download):
    path = Path(__file__).parent / "data" / f"info_{name}_{date.today()}.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        download().to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def chart(path):
    rows = get(path, startDateTime="200901010000", endDateTime=f"{date.today():%Y%m%d}0000")
    d = pd.DataFrame(rows).set_index("localDate")
    d.index = pd.to_datetime(d.index)
    return d[[c for c in ("closePrice", "accumulatedTradingVolume", "foreignRetentionRate") if c in d]].astype(float)


def paged(path):
    out, page = {}, 1
    while rows := get(path, page=page, pageSize=60):
        new = {r["localTradedAt"][:10]: float(r["closePrice"].replace(",", "")) for r in rows}
        if not new.keys() - out.keys() or min(new) < "2009-01-01":
            break
        out |= new
        page += 1
    return pd.DataFrame({"closePrice": out}).rename(index=pd.Timestamp).sort_index()


def change(s, days):
    """days일 변화를 최근 60일 변동성으로 나눈 값. rrl.features와 같은 방식."""
    return (s.diff(days) / (s.diff().rolling(60).std() * days**0.5)).clip(-3, 3)


def known_before(s, index):
    """한국 날짜마다, 그보다 앞선 날짜의 마지막 값."""
    s = s.dropna()
    where = s.index.searchsorted(index, side="left") - 1
    return np.where(where >= 0, s.to_numpy()[np.maximum(where, 0)], np.nan)


def extra_features(code, index):
    own = cached(code, lambda: chart(f"chart/domestic/item/{code}/day"))
    ext = {k: cached(k, lambda: chart(CHART[k]) if k in CHART else paged(PAGED[k]))["closePrice"] for k in (*CHART, *PAGED)}
    volume, foreign = own["accumulatedTradingVolume"].replace(0, np.nan), own["foreignRetentionRate"].replace(0, np.nan).ffill()
    if code in SPLITS:
        day, ratio = SPLITS[code]
        volume[volume.index < day] *= ratio
    vix = np.log(ext["VIX"])
    log = {k: np.log(ext[k]) for k in ("SPX", "USDKRW", "BOND")}
    out = pd.DataFrame(index=index)
    out["volume_5_60"] = np.log(volume.rolling(5, 1).mean() / volume.rolling(60, 40).mean()).reindex(index).clip(-3, 3)
    out["volume_1_20"] = np.log(volume.ffill() / volume.rolling(20, 10).mean()).reindex(index).clip(-3, 3)
    late = {
        "foreign_5": change(foreign, 5), "foreign_20": change(foreign, 20),
        "usdkrw_5": change(log["USDKRW"], 5), "usdkrw_20": change(log["USDKRW"], 20),
        "bond_5": change(log["BOND"], 5), "bond_20": change(log["BOND"], 20),
        "spx_1": change(log["SPX"], 1), "spx_20": change(log["SPX"], 20),
        "vix_level": ((vix - vix.rolling(60).mean()) / vix.rolling(60).std()).clip(-3, 3), "vix_5": change(vix, 5),
    }
    for k, s in late.items():
        out[k] = known_before(s, index)
    return out
