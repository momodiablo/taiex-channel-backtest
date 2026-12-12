"""分析主程式：逐項核對筆記宣稱的數字。

產出：
- data/tr_index.csv（報酬指數日序列）
- data/results_summary.json（全部核對數字）
- 終端機印出對照表
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/workspace/backtest/taiex-channel"))
from backtest import (build_price_series, build_tr_series, irr_monthly,
                      load_all, max_drawdown, run_simulation)

BASE = os.path.expanduser("~/workspace/backtest/taiex-channel")
DATA = os.path.join(BASE, "data")


def idx_of(dates, y, m, first=True):
    di = pd.DatetimeIndex(dates)
    mask = (di.year == y) & (di.month == m)
    ii = np.where(mask)[0]
    return int(ii[0]) if first else int(ii[-1])


def window_irr(values, start_idx, end_idx, n_months):
    """給定帳戶價值序列與窗口，算年化 IRR（每月投入 1 萬、期末領回）。"""
    # 投入時點：窗口內每個月第一個交易日（月序 0..n_months-1）
    di = pd.DatetimeIndex(dates_global)
    sub = di[start_idx:end_idx + 1]
    months = sub.to_period("M")
    firsts = np.concatenate([[True], months[1:] != months[:-1]])
    assert firsts.sum() == n_months, (firsts.sum(), n_months)
    cfs = [-10000.0] * n_months + [float(values[-1])]
    times = list(range(n_months)) + [n_months]
    r_m = irr_monthly(cfs, times)
    return (1 + r_m) ** 12 - 1


dates_global = None


def main():
    global dates_global
    tr_df = build_tr_series()
    tr_df, sig, dates, p1, p2, rc, tgt_eff = load_all()
    dates_global = dates
    di = pd.DatetimeIndex(dates)
    results = {}

    # ---------------------------------------------------------- 訊號基本檢查
    sw = pd.read_csv(os.path.join(DATA, "switches.csv"), parse_dates=["date"])
    sw06 = sw[(sw["date"] >= "2006-01-01")]
    results["switches_total_2005_2026"] = int(len(sw))
    results["switches_2006_2026"] = int(len(sw06))
    years = (di[-1] - di[0]).days / 365.25
    results["switches_per_year_all"] = len(sw) / years
    results["switches_per_year_2006_2026"] = len(sw06) / 21.0
    seg = np.diff(sw["date"].values).astype("timedelta64[D]").astype(float)
    results["segment_days_mean"] = float(seg.mean())
    results["segment_days_median"] = float(np.median(seg))

    # 2026-12-11 狀態與觸發價
    row = sig[sig["date"] == "2026-12-11"].iloc[0]
    atr = float(row["atr"])
    trig = float(row["track_extreme"]) * math.exp(3 * atr)
    s_new = math.sqrt(float(row["upper"]) * float(row["track_extreme"]))
    results["dec11"] = {
        "close": float(row["close"]), "atr": atr, "upper": float(row["upper"]),
        "lower": float(row["lower"]), "S": float(row["S"]),
        "s_move": row["s_move"], "state": row["state"],
        "target": float(row["target"]),
        "trigger_close_for_low_confirm": trig,
        "S_redrawn_if_confirmed": s_new,
    }

    # ---------------------------------------------------------- 主區間回測
    one = np.full(len(dates), 1.0)          # 定期定額 1.0 倍
    fixed118 = np.full(len(dates), 1.18)    # 固定 1.18 倍
    periods = {
        "2006-2015": ("2006-01-03", "2015-12-31", 120),
        "2016-2026": ("2016-01-04", "2026-12-11", 132),
    }
    for name, (s, e, nm) in periods.items():
        si = int(np.where(di == pd.Timestamp(s))[0][0])
        ei = int(np.where(di == pd.Timestamp(e))[0][0])
        out = {}
        for label, tgt in (("strategy", tgt_eff), ("dca", one), ("fixed118", fixed118)):
            vals, levs, cost = run_simulation(dates, p1, p2, rc, tgt, si, ei)
            out[label] = {
                "final": float(vals[-1]),
                "irr_ann": float(window_irr(vals, si, ei, nm)),
                "maxdd": float(max_drawdown(vals)),
                "cost": float(cost),
            }
        results[f"period_{name}"] = out
        print(f"[{name}] strategy final={out['strategy']['final']:,.0f} "
              f"irr={out['strategy']['irr_ann']*100:.1f}% | "
              f"dca final={out['dca']['final']:,.0f} irr={out['dca']['irr_ann']*100:.1f}% | "
              f"fixed1.18 final={out['fixed118']['final']:,.0f} irr={out['fixed118']['irr_ann']*100:.1f}%")

    # ---------------------------------------------------------- 連續帳戶（年度分析）
    si = int(np.where(di == pd.Timestamp("2006-01-03"))[0][0])
    ei = len(dates) - 1
    vals_s, _, _ = run_simulation(dates, p1, p2, rc, tgt_eff, si, ei)
    vals_d, _, _ = run_simulation(dates, p1, p2, rc, one, si, ei)
    tr_close = tr_df["tr_close"].to_numpy(dtype=float)
    annual = {}
    for y in range(2007, 2027):
        e_y = idx_of(dates, y, 12, first=False)
        s_y = idx_of(dates, y - 1, 12, first=False)
        contrib = 120000.0
        for label, vals in (("strategy", vals_s), ("dca", vals_d)):
            a = (vals[e_y - si] - vals[s_y - si] - contrib) / vals[s_y - si]
            b = vals[e_y - si] / (vals[s_y - si] + contrib) - 1
            annual.setdefault(y, {})[label] = {"defA": float(a), "defB": float(b)}
        annual[y]["index_tr"] = float(tr_close[e_y] / tr_close[s_y] - 1)
    results["annual"] = annual
    worst_s_A = min(annual.items(), key=lambda kv: kv[1]["strategy"]["defA"])
    worst_d_A = min(annual.items(), key=lambda kv: kv[1]["dca"]["defA"])
    worst_s_B = min(annual.items(), key=lambda kv: kv[1]["strategy"]["defB"])
    worst_d_B = min(annual.items(), key=lambda kv: kv[1]["dca"]["defB"])
    results["worst_year"] = {
        "strategy_defA": [worst_s_A[0], worst_s_A[1]["strategy"]["defA"]],
        "dca_defA": [worst_d_A[0], worst_d_A[1]["dca"]["defA"]],
        "strategy_defB": [worst_s_B[0], worst_s_B[1]["strategy"]["defB"]],
        "dca_defB": [worst_d_B[0], worst_d_B[1]["dca"]["defB"]],
    }

    # ---------------------------------------------------------- 滾動十年（131 段）
    starts = []
    y, m = 2006, 1
    for _ in range(131):
        starts.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    rows = []
    for (y, m) in starts:
        si = idx_of(dates, y, m, first=True)
        ey, em = y, m + 119
        while em > 12:
            ey, em = ey + 1, em - 12
        ei = idx_of(dates, ey, em, first=False)
        vals_s, _, _ = run_simulation(dates, p1, p2, rc, tgt_eff, si, ei)
        vals_d, _, _ = run_simulation(dates, p1, p2, rc, one, si, ei)
        rows.append({
            "start": f"{y}-{m:02d}",
            "irr_s": window_irr(vals_s, si, ei, 120),
            "irr_d": window_irr(vals_d, si, ei, 120),
            "dd_s": max_drawdown(vals_s),
            "dd_d": max_drawdown(vals_d),
        })
    roll = pd.DataFrame(rows)
    roll.to_csv(os.path.join(DATA, "rolling_10y.csv"), index=False)
    results["rolling10y"] = {
        "n": len(roll),
        "irr_median_strategy": float(roll["irr_s"].median()),
        "irr_median_dca": float(roll["irr_d"].median()),
        "strategy_wins": int((roll["irr_s"] > roll["irr_d"]).sum()),
        "dd_median_strategy": float(roll["dd_s"].median()),
        "dd_worst_strategy": float(roll["dd_s"].min()),
        "dd_median_dca": float(roll["dd_d"].median()),
        "dd_worst_dca": float(roll["dd_d"].min()),
    }

    # ---------------------------------------------------------- 滾動五年（第 5 節對照）
    starts5 = []
    y, m = 2006, 1
    while (y, m) <= (2021, 12):
        starts5.append((y, m))
        m += 1
        if m == 13:
            y, m = y + 1, 1
    rows5 = []
    for (y, m) in starts5:
        si = idx_of(dates, y, m, first=True)
        ey, em = y, m + 59
        while em > 12:
            ey, em = ey + 1, em - 12
        ei = idx_of(dates, ey, em, first=False)
        vals_s, _, _ = run_simulation(dates, p1, p2, rc, tgt_eff, si, ei)
        vals_f, _, _ = run_simulation(dates, p1, p2, rc, fixed118, si, ei)
        rows5.append({
            "start": f"{y}-{m:02d}",
            "irr_s": window_irr(vals_s, si, ei, 60),
            "irr_f": window_irr(vals_f, si, ei, 60),
            "dd_s": max_drawdown(vals_s),
            "dd_f": max_drawdown(vals_f),
        })
    roll5 = pd.DataFrame(rows5)
    roll5.to_csv(os.path.join(DATA, "rolling_5y.csv"), index=False)
    results["rolling5y_vs_fixed118"] = {
        "n": len(roll5),
        "irr_median_strategy": float(roll5["irr_s"].median()),
        "irr_median_fixed118": float(roll5["irr_f"].median()),
        "dd_median_strategy": float(roll5["dd_s"].median()),
        "dd_median_fixed118": float(roll5["dd_f"].median()),
    }

    # ---------------------------------------------------------- 偏多／偏空期間指數報酬
    r_tr = np.concatenate([[0.0], tr_close[1:] / tr_close[:-1] - 1.0])
    eff = tgt_eff
    mask = (di >= "2006-01-01")
    for lev in (1.5, 0.5):
        sel = mask & (eff == lev)
        # 年化 = (Π(1+r))^(252/N) - 1
        cum = float(np.prod(1 + r_tr[sel]))
        n_days = int(sel.sum())
        results[f"index_ann_when_{lev}"] = cum ** (252.0 / n_days) - 1
        results[f"index_days_when_{lev}"] = n_days

    with open(os.path.join(DATA, "results_summary.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    print("\n==== 摘要 ====")
    print(json.dumps(results, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
