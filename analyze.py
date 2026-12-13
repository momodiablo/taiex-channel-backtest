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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import (build_price_series, build_tr_series, irr_monthly,
                      load_all, max_drawdown, run_simulation)

BASE = os.path.dirname(os.path.abspath(__file__))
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
        "2006-2015": ((2006, 1), (2015, 12), 120),
        "2016-2026": ((2016, 1), (2026, 12), 132),
    }
    for name, ((sy, sm), (ey, em), nm) in periods.items():
        si = idx_of(dates, sy, sm, first=True)
        ei = idx_of(dates, ey, em, first=False)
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

    # ---------------------------------------------------------- 滑價對照（2026-12-13 新增）
    # 策略在滑價 0 / 5 / 10 bps 下的兩段表現。最大回撤分兩種口徑：
    # (a) 每月投入帳戶口徑：run_simulation 的帳戶價值序列；
    # (b) 時間加權口徑：整筆投入（initial_capital=1.0、monthly=0）的
    #     帳戶價值序列最大回撤。滑價成本與手續費／稅分開統計。
    slip_comp = {}
    for name, ((sy, sm), (ey, em), nm) in periods.items():
        si = idx_of(dates, sy, sm, first=True)
        ei = idx_of(dates, ey, em, first=False)
        slip_comp[name] = {}
        for bps in (0, 5, 10):
            vals, _levs, cost, slip = run_simulation(
                dates, p1, p2, rc, tgt_eff, si, ei,
                slippage_bps=bps, return_breakdown=True)
            vals_tw, _, _, _ = run_simulation(
                dates, p1, p2, rc, tgt_eff, si, ei, monthly=0.0,
                initial_capital=1.0, slippage_bps=bps, return_breakdown=True)
            slip_comp[name][f"{bps}bps"] = {
                "irr_ann": float(window_irr(vals, si, ei, nm)),
                "final": float(vals[-1]),
                "maxdd_account": float(max_drawdown(vals)),
                "maxdd_time_weighted": float(max_drawdown(vals_tw)),
                "cost_fee_tax": float(cost),
                "cost_slippage": float(slip),
                "cost_total": float(cost + slip),
            }
            print(f"[滑價 {name} {bps}bps] irr="
                  f"{slip_comp[name][f'{bps}bps']['irr_ann']*100:.2f}% "
                  f"final={vals[-1]:,.0f} "
                  f"dd_account={max_drawdown(vals)*100:.2f}% "
                  f"dd_tw={max_drawdown(vals_tw)*100:.2f}% "
                  f"slip_cost={slip:,.0f}")
    results["slippage_comparison"] = slip_comp
    with open(os.path.join(DATA, "slippage_comparison.json"), "w") as f:
        json.dump(slip_comp, f, ensure_ascii=False, indent=2, default=float)

    # ---------------------------------------------------------- 連續帳戶（年度分析）
    si = idx_of(dates, 2006, 1, first=True)
    ei = len(dates) - 1
    vals_s_cont, _, _ = run_simulation(dates, p1, p2, rc, tgt_eff, si, ei)
    vals_d_cont, _, _ = run_simulation(dates, p1, p2, rc, one, si, ei)
    tr_close = tr_df["tr_close"].to_numpy(dtype=float)
    annual = {}
    for y in range(2007, 2027):
        e_y = idx_of(dates, y, 12, first=False)
        s_y = idx_of(dates, y - 1, 12, first=False)
        contrib = 120000.0
        for label, vals in (("strategy", vals_s_cont), ("dca", vals_d_cont)):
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

    # ---- 額外定義：連續帳戶切片的回撤、時間加權年報酬、滾動 12 個月 ----
    # 注意：滾動視窗迴圈已覆寫 si/ei，這裡重新取連續帳戶的起始索引。
    si_cont = idx_of(dates, 2006, 1, first=True)
    # (a) 連續帳戶（2006 起不間斷投入）在每個十年窗口內的帳戶價值最大回撤
    dd_slice = {"strategy": [], "dca": []}
    for (y, m) in starts:
        si2 = idx_of(dates, y, m, first=True)
        ey, em = y, m + 119
        while em > 12:
            ey, em = ey + 1, em - 12
        ei2 = idx_of(dates, ey, em, first=False)
        dd_slice["strategy"].append(max_drawdown(vals_s_cont[si2 - si_cont:ei2 - si_cont + 1]))
        dd_slice["dca"].append(max_drawdown(vals_d_cont[si2 - si_cont:ei2 - si_cont + 1]))
    results["rolling10y_continuous_slice_dd"] = {
        "dd_median_strategy": float(np.median(dd_slice["strategy"])),
        "dd_worst_strategy": float(np.min(dd_slice["strategy"])),
        "dd_median_dca": float(np.median(dd_slice["dca"])),
        "dd_worst_dca": float(np.min(dd_slice["dca"])),
    }
    # (b) 時間加權年報酬：以每日帳戶報酬複利（排除投入金流影響）
    di_full = pd.DatetimeIndex(dates)
    months_full = di_full.to_period("M")
    first_full = np.concatenate([[True], months_full[1:] != months_full[:-1]])
    contrib_day = np.where(first_full, 10000.0, 0.0)
    tw_annual = {}
    for label, vals in (("strategy", vals_s_cont), ("dca", vals_d_cont)):
        # vals 對應全球索引 si_cont..ei；先補齊 2006-01-03 之前為 0
        vfull = np.concatenate([np.zeros(si_cont), vals])
        rport = np.zeros(len(vfull))
        rport[1:] = (vfull[1:] - vfull[:-1] - contrib_day[1:]) / np.where(vfull[:-1] > 0, vfull[:-1], np.nan)
        rport[0] = 0.0
        for y in range(2007, 2027):
            m = (di_full.year == y)
            tw_annual.setdefault(y, {})[label] = float(np.prod(1 + rport[m][~np.isnan(rport[m])]) - 1)
    results["tw_annual"] = tw_annual
    worst_tw_s = min(((y, v["strategy"]) for y, v in tw_annual.items()), key=lambda kv: kv[1])
    worst_tw_d = min(((y, v["dca"]) for y, v in tw_annual.items()), key=lambda kv: kv[1])
    results["worst_year_tw"] = {
        "strategy": [worst_tw_s[0], worst_tw_s[1]],
        "dca": [worst_tw_d[0], worst_tw_d[1]],
    }
    # (c) 帳戶價值滾動 12 個月報酬最差（連續帳戶）
    worst12 = {}
    for label, vals in (("strategy", vals_s_cont), ("dca", vals_d_cont)):
        vfull = np.concatenate([np.zeros(si_cont), vals])
        r12 = vfull[252:] / vfull[:-252] - 1
        worst12[label] = float(np.nanmin(r12))
    results["worst_12m_value_return"] = worst12

    # ---- 假設檢驗：整筆投入（時間加權）的回撤與年報酬 ----
    # 筆記的最大回撤與最差年度數字，比「每月投入帳戶」的量測大得多，
    # 懷疑是按整筆投入（不含後續投入的現金流緩衝）計算。另行驗證。
    from backtest import weights as _w
    r_tr = np.concatenate([[0.0], tr_close[1:] / tr_close[:-1] - 1.0])
    eff = tgt_eff
    mask = (di >= "2006-01-01")
    r_price = np.concatenate([[0.0], tr_df["price_close"].to_numpy(dtype=float)[1:]
                              / tr_df["price_close"].to_numpy(dtype=float)[:-1] - 1.0])
    r1p = r_price - 0.002 / 252
    r2p = 2.0 * r_price - 0.01 / 252 - 0.0116 / 252
    # 策略每日時間加權報酬（按生效目標權重；報酬指數基礎與價格指數基礎各一版）
    strat_r_tr = np.zeros(len(dates))
    strat_r_pr = np.zeros(len(dates))
    for i, t in enumerate(tgt_eff):
        t = float(t)
        if np.isnan(t):
            t = 0.5  # 通道尚未建立的初期（2005 年），保守以 0.5 倍計
        w1, w2 = _w(t)
        wc = 1 - w1 - w2
        strat_r_tr[i] = w1 * (r_tr[i] - 0.002 / 252) + w2 * (2 * r_tr[i] - 0.01 / 252 - 0.0116 / 252) + wc * (0.01 / 252)
        strat_r_pr[i] = w1 * r1p[i] + w2 * r2p[i] + wc * (0.01 / 252)
    dca_r_tr = r_tr - 0.002 / 252
    dca_r_pr = r1p

    def lump_dd(ret, si2, ei2):
        v = np.cumprod(1 + ret[si2:ei2 + 1])
        peak = np.maximum.accumulate(v)
        return float((v / peak - 1).min())

    dd_lump = {"strategy": [], "dca": []}
    for (y, m) in starts:
        si2 = idx_of(dates, y, m, first=True)
        ey, em = y, m + 119
        while em > 12:
            ey, em = ey + 1, em - 12
        ei2 = idx_of(dates, ey, em, first=False)
        dd_lump["strategy"].append(lump_dd(strat_r_tr, si2, ei2))
        dd_lump["dca"].append(lump_dd(dca_r_tr, si2, ei2))
    results["rolling10y_lumpsum_dd"] = {
        "dd_median_strategy": float(np.median(dd_lump["strategy"])),
        "dd_worst_strategy": float(np.min(dd_lump["strategy"])),
        "dd_median_dca": float(np.median(dd_lump["dca"])),
        "dd_worst_dca": float(np.min(dd_lump["dca"])),
    }
    # 時間加權曆年報酬（價格指數基礎）
    tw_pr = {}
    for y in range(2007, 2027):
        msk = (di.year == y)
        tw_pr[y] = {
            "strategy": float(np.prod(1 + strat_r_pr[msk]) - 1),
            "dca": float(np.prod(1 + dca_r_pr[msk]) - 1),
        }
    results["tw_annual_price_basis"] = tw_pr
    wst_pr_s = min(((y, v["strategy"]) for y, v in tw_pr.items()), key=lambda kv: kv[1])
    wst_pr_d = min(((y, v["dca"]) for y, v in tw_pr.items()), key=lambda kv: kv[1])
    results["worst_year_tw_price_basis"] = {"strategy": [wst_pr_s[0], wst_pr_s[1]],
                                            "dca": [wst_pr_d[0], wst_pr_d[1]]}
    # 滾動 12 個月時間加權報酬最差
    def worst_roll12(ret):
        v = np.cumprod(1 + ret)
        r12 = v[252:] / v[:-252] - 1
        return float(np.nanmin(r12))
    results["worst_12m_tw"] = {
        "strategy": worst_roll12(strat_r_tr),
        "dca": worst_roll12(dca_r_tr),
    }
    # 偏多／偏空期間指數年化報酬，分段（2006-2015、2016-2026）
    for (y0, y1) in ((2006, 2015), (2016, 2026)):
        for lev in (1.5, 0.5):
            sel = mask & (eff == lev) & (di.year >= y0) & (di.year <= y1)
            cum = float(np.prod(1 + r_tr[sel]))
            nd = int(sel.sum())
            results[f"index_ann_{y0}_{y1}_when_{lev}"] = cum ** (252.0 / nd) - 1 if nd else float("nan")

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
