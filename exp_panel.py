"""종목을 200개로 늘리면 달라지는지 보는 실험.  python exp_panel.py   (2020년까지만 쓴다)

1. 시장 상황 16가지마다 다음 하루 수익률이 운과 구분되는가. 그냥 수익률과, 그날 평균보다 더 번 폭으로 잰다.
2. 200종목이 함께 채운 점수표는 200종목을 똑같이 나눠 산 것을 이기는가. 2014~2020년을 네 번에 나눠 채점한다.
"""
import numpy as np
import pandas as pd

import panel
from backtest import metrics
from exp_info import FOLDS, START
from exp_ma_sweep import SPLIT
from exp_rrl import diff_ci, save

COST, TAX = 0.00065, 0.002
FILES = ("exp_panel.py", "panel.py", "qlearn.py")


def plans(k, ret, can, cut):
    """전략별 비중. 점수표는 매번 그 전까지의 자료로만 만든다."""
    on = k >= 0
    relative = panel.excess(k, ret)
    absolute, better, eager = [], [], []
    for a, b in zip(cut, cut[1:]):
        # eager는 첫 결과를 본 뒤에 더했다: 비용을 모르는 채 배워서, 신호를 있는 그대로 따라간다
        for out, r, cost, tax in ((absolute, ret, COST, TAX), (better, relative, COST, TAX), (eager, relative, 0, 0)):
            q = panel.shared_table(k[: a - 2], r[: a - 2], can[: a - 2], cost, tax)
            out.append(panel.follow(q, k[:b], can[:b])[a:b])
    on = on[cut[0] :]
    each = on / on.sum(1, keepdims=True)
    share = lambda h: np.where(h.sum(1, keepdims=True) > 0, h / np.maximum(h.sum(1, keepdims=True), 1), each)
    return {"모두 똑같이": each, "살지 말지": np.vstack(absolute) * each, "더 나은 종목만": share(np.vstack(better)), "비용을 잊고 신호대로": share(np.vstack(eager))}


if __name__ == "__main__":
    days, k, ret, can = panel.build(*panel.load(), START, SPLIT)
    print("날짜", len(days), "종목", k.shape[1], "종목·날", int((k >= 0).sum()))
    stats = []
    for kind, r in (("그냥 수익률", ret), ("평균보다 더", panel.excess(k, ret))):
        s = panel.by_situation(k, r).assign(kind=kind)
        s["clear"] = (s["mean"].abs() > 1.96 * s["sem"]).astype(int)
        s["strict"] = (s["mean"].abs() > 2.95 * s["sem"]).astype(int)  # 16번 재봤다는 것까지 감안한 기준(본페로니)
        s["worth"] = (s["naive"] / s["sem"]) ** 2 * s["count"] / s["days"]  # 하루에 실제로 몇 종목치 정보인가
        for half, rows in (("early", days < "2016"), ("late", days >= "2016")):
            part = panel.by_situation(k[rows], r[rows])
            s[half], s[half + "_sem"] = part["mean"], part["sem"]
        stats.append(s)
    stats = pd.concat(stats)
    shown = stats.copy()
    shown[["mean", "sem", "naive", "early", "early_sem", "late", "late_sem"]] *= 100
    print(shown.round(3).to_string(), "\n", stats.groupby("kind", sort=False)[["clear", "strict"]].sum())

    cut = days.searchsorted(pd.to_datetime(FOLDS))
    index, r = days[cut[0] :], ret[cut[0] :]
    nets, rows = {}, []
    plan = plans(k, ret, can, cut)
    for name, weight in plan.items():
        net = pd.Series(panel.portfolio(weight, r, COST, TAX), index=index)
        free = pd.Series(panel.portfolio(weight, r, 0, 0), index=index)
        nets[name] = net
        lo, hi = diff_ci(net, nets["모두 똑같이"])
        flo, fhi = diff_ci(free, pd.Series(panel.portfolio(plan["모두 똑같이"], r, 0, 0), index=index))
        m, h = metrics(net), metrics(nets["모두 똑같이"])
        rows.append({"name": name, "sharpe": m["Sharpe"], "edge": m["Sharpe"] - h["Sharpe"], "lo": lo, "hi": hi, "cagr": m["CAGR"], "vol": m["변동성"], "mdd": m["MDD"],
                     "free_sharpe": metrics(free)["Sharpe"], "free_cagr": metrics(free)["CAGR"], "free_lo": flo, "free_hi": fhi, "stocks": float((weight > 0).sum(1).mean()),
                     "turnover": float(np.abs(np.diff(weight, axis=0)).sum(1).mean() * 250 / 2)})
    rows = pd.DataFrame(rows)
    print(rows.round(3).to_string())
    note = "2011-03-31 코스피 200 종목(나무위키 r4 판), 주가는 네이버 증권"
    save("panel_stats", shown, note, FILES)
    save("panel_plans", rows, note, FILES)
