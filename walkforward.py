"""Walk-forward 驗證：轉折通道策略是否過擬合。

設計（誠實、防過擬合）：
- 訓練 5 年、測試 2 年、步進 2 年，測試段不重疊。第一個窗口訓練
  2006–2010、測試 2011–2012；最後一個窗口訓練 2020–2024、測試
  2025–2026（資料只到 2026-12-11，測試段約 23 個月）。
- 參數網格：k ∈ [1.5, 2, 3, 4]，atr_n ∈ [10, 14, 20]，共 12 組。
  各參數組合的訊號只算一次並快取（signal.py 是逐日迴圈），再重複用。
- 挑選規則（每個窗口，只看訓練段）：年化 IRR 最高者勝出；若最高與
  次高 IRR 相差在 0.5 個百分點以內，改選其中最大回撤（每月投入帳戶
  口徑）較小者。挑好後原封不動跑測試段，不再調參。
- 對照組：同一測試段的定期定額（1.0 倍）與固定 k=3（atr_n=14）。
- 滑價用新預設 5 bps；每月投入 10,000 元；IRR 以每月現金流計。
- 限制（見 REPORT 第 8 節）：訓練窗口彼此重疊（步進 2 年 < 訓練 5 年）、
  測試窗口只有 8 個、00631L 在 2014 年以前仍是合成模擬。

產出：data/walkforward.csv（每窗口明細）、
data/walkforward_summary.json（彙總）。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import (build_price_series, build_tr_series, irr_monthly,
                      load_all, max_drawdown, run_simulation)
from signal import compute_signal

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

K_GRID = [1.5, 2.0, 3.0, 4.0]
ATR_GRID = [10, 14, 20]
SLIPPAGE_BPS = 5.0
MONTHLY = 10000.0

# 訓練 5 年（60 個月）、測試 2 年（24 個月）、步進 2 年（24 個月）
WINDOWS = [
    ((2006, 1), (2011, 1)),
    ((2008, 1), (2013, 1)),
    ((2010, 1), (2015, 1)),
    ((2012, 1), (2017, 1)),
    ((2014, 1), (2019, 1)),
    ((2016, 1), (2021, 1)),
    ((2018, 1), (2023, 1)),
    ((2020, 1), (2025, 1)),
]


def idx_of(dates, y, m, first=True):
    di = pd.DatetimeIndex(dates)
    mask = (di.year == y) & (di.month == m)
    ii = np.where(mask)[0]
    return int(ii[0]) if first else int(ii[-1])


def add_months(y, m, dm):
    m += dm
    while m > 12:
        y, m = y + 1, m - 12
    while m < 1:
        y, m = y - 1, m + 12
    return y, m


def window_irr_local(dates, values, start_idx, end_idx):
    """窗口內每月投入 1 萬、期末領回的年化 IRR。"""
    di = pd.DatetimeIndex(dates)
    sub = di[start_idx:end_idx + 1]
    months = sub.to_period("M")
    firsts = np.concatenate([[True], months[1:] != months[:-1]])
    n_months = int(firsts.sum())
    cfs = [-MONTHLY] * n_months + [float(values[-1])]
    times = list(range(n_months)) + [n_months]
    r_m = irr_monthly(cfs, times)
    return (1 + r_m) ** 12 - 1, n_months


def effective_target(sig_df):
    """訊號收盤判定、下一個交易日收盤成交 → 目標陣列右移一日；
    通道尚未建立的初期 NaN 以 0.5 倍計（與 analyze.py 時間加權計算一致）。"""
    raw = sig_df["target"].to_numpy(dtype=float)
    eff = np.concatenate([[raw[0]], raw[:-1]])
    eff = np.where(np.isnan(eff), 0.5, eff)
    return eff


def main():
    tr_df = build_tr_series()
    # 價格序列與日期（不依賴預設 signal.csv 的目標）
    p1, p2, rc, _r_tr = build_price_series(tr_df)
    dates = tr_df["date"].to_numpy()
    di = pd.DatetimeIndex(dates)

    # ---- 快取 12 組參數的訊號（各算一次） ----
    targets = {}
    for k in K_GRID:
        for atr_n in ATR_GRID:
            sig_df, _ev = compute_signal(k=k, atr_n=atr_n, write=False)
            targets[(k, atr_n)] = effective_target(sig_df)
            print(f"訊號快取：k={k}, atr_n={atr_n} 完成", flush=True)
    one = np.full(len(dates), 1.0)  # 定期定額
    fixed = targets[(3.0, 14)]      # 固定 k=3 對照組

    rows = []
    for (ty, tm), (sy, sm) in WINDOWS:
        t_end_y, t_end_m = add_months(ty, tm, 60 - 1)   # 訓練 60 個月
        s_end_y, s_end_m = add_months(sy, sm, 24 - 1)   # 測試 24 個月
        tri = idx_of(dates, ty, tm, first=True)
        tri_e = idx_of(dates, t_end_y, t_end_m, first=False)
        tei = idx_of(dates, sy, sm, first=True)
        tei_e = idx_of(dates, s_end_y, s_end_m, first=False)
        # 訓練段：每組參數各跑一次，挑最佳
        scored = []
        for (k, atr_n), tgt in targets.items():
            vals, _levs, _c = run_simulation(
                dates, p1, p2, rc, tgt, tri, tri_e,
                monthly=MONTHLY, slippage_bps=SLIPPAGE_BPS)
            irr, _nm = window_irr_local(dates, vals, tri, tri_e)
            dd = max_drawdown(vals)
            scored.append({"k": k, "atr_n": atr_n, "train_irr": irr,
                           "train_dd": dd})
        scored.sort(key=lambda r: r["train_irr"], reverse=True)
        best_irr = scored[0]["train_irr"]
        # 0.5pp 以內者，改選回撤較小者
        near = [r for r in scored if best_irr - r["train_irr"] <= 0.005]
        near.sort(key=lambda r: r["train_dd"], reverse=True)
        best = near[0]
        # 測試段：最佳組合、定期定額、固定 k=3
        vals_b, _, _ = run_simulation(
            dates, p1, p2, rc, targets[(best["k"], best["atr_n"])],
            tei, tei_e, monthly=MONTHLY, slippage_bps=SLIPPAGE_BPS)
        vals_d, _, _ = run_simulation(
            dates, p1, p2, rc, one, tei, tei_e,
            monthly=MONTHLY, slippage_bps=SLIPPAGE_BPS)
        vals_f, _, _ = run_simulation(
            dates, p1, p2, rc, fixed, tei, tei_e,
            monthly=MONTHLY, slippage_bps=SLIPPAGE_BPS)
        irr_b, nm = window_irr_local(dates, vals_b, tei, tei_e)
        irr_d, _ = window_irr_local(dates, vals_d, tei, tei_e)
        irr_f, _ = window_irr_local(dates, vals_f, tei, tei_e)
        row = {
            "train_start": f"{ty}-{tm:02d}",
            "train_end": f"{t_end_y}-{t_end_m:02d}",
            "test_start": f"{sy}-{sm:02d}",
            "test_end": f"{s_end_y}-{s_end_m:02d}",
            "test_months": nm,
            "best_k": best["k"],
            "best_atr_n": best["atr_n"],
            "train_irr": best["train_irr"],
            "train_dd": best["train_dd"],
            "test_irr": irr_b,
            "test_irr_dca": irr_d,
            "test_irr_fixed_k3": irr_f,
            "test_dd": max_drawdown(vals_b),
            "test_dd_dca": max_drawdown(vals_d),
            "test_final": float(vals_b[-1]),
            "test_final_dca": float(vals_d[-1]),
        }
        rows.append(row)
        print(f"[{row['test_start']}–{row['test_end']}] 最佳 k={best['k']} "
              f"atr={best['atr_n']} 訓練 IRR={best['train_irr']*100:.1f}% → "
              f"測試 IRR={irr_b*100:.1f}%（定期定額 {irr_d*100:.1f}%、"
              f"k=3 {irr_f*100:.1f}%）", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, "walkforward.csv"), index=False)

    test_irr = df["test_irr"].to_numpy()
    test_dca = df["test_irr_dca"].to_numpy()
    test_f3 = df["test_irr_fixed_k3"].to_numpy()
    # 樣本外合計 IRR：把 8 個測試段的現金流接起來算（每月投入不間斷）
    # 簡化做法：以各測試段 IRR 的算術平均與幾何平均並列，並註明非複合總報酬。
    summary = {
        "design": {
            "train_years": 5, "test_years": 2, "step_years": 2,
            "k_grid": K_GRID, "atr_grid": ATR_GRID,
            "slippage_bps": SLIPPAGE_BPS, "monthly": MONTHLY,
            "selection_rule": "訓練段年化 IRR 最高者；與最高相差 0.5pp 以內者改選最大回撤較小者",
        },
        "n_windows": len(df),
        "test_irr_mean": float(np.mean(test_irr)),
        "test_irr_dca_mean": float(np.mean(test_dca)),
        "test_irr_fixed_k3_mean": float(np.mean(test_f3)),
        "test_irr_median": float(np.median(test_irr)),
        "wins_vs_dca": int((test_irr > test_dca).sum()),
        "wins_vs_fixed_k3": int((test_irr > test_f3).sum()),
        "best_params_counts": {
            f"k={k},atr={a}": int(((df["best_k"] == k) & (df["best_atr_n"] == a)).sum())
            for k in K_GRID for a in ATR_GRID
            if int(((df["best_k"] == k) & (df["best_atr_n"] == a)).sum()) > 0
        },
        "most_common_params": df.groupby(["best_k", "best_atr_n"]).size().idxmax(),
        "test_dd_mean": float(df["test_dd"].mean()),
        "test_dd_worst": float(df["test_dd"].min()),
        "test_dd_dca_mean": float(df["test_dd_dca"].mean()),
        "limitations": [
            "訓練窗口彼此重疊（步進 2 年 < 訓練 5 年），訓練段不是獨立樣本",
            "測試窗口只有 8 個，勝負次數的統計力有限",
            "00631L 在 2014 年以前是合成模擬，2011–2014 年測試段的槓桿部位當時買不到",
            "測試段合計 IRR 以各窗口 IRR 平均計，非單一連續帳戶的複合報酬",
        ],
    }
    # most_common_params 含 numpy 型別，轉成字串以便 JSON 序列化
    mc = summary["most_common_params"]
    summary["most_common_params"] = {"k": float(mc[0]), "atr_n": int(mc[1])}
    summary["most_common_count"] = int(
        ((df["best_k"] == mc[0]) & (df["best_atr_n"] == mc[1])).sum())
    with open(os.path.join(DATA, "walkforward_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    print("\n==== 彙總 ====")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
