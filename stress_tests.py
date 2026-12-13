"""壓力測試：(一) ATR 連動滑價、(二) T+2 執行，另加合併加測。

- 不動 backtest.py 的預設行為：變體只用新參數
  run_simulation(slippage_arr=...) 與 load_all(exec_lag=...)。
- 資料直接用現有 data/（tr_index.csv、signal.csv），不重抓。
- 指標口徑與 REPORT.md 第 8.1 節一致：年化 IRR 為每月投入 1 萬帳戶、
  期末價值、最大回撤分每月投入帳戶與時間加權（initial_capital=1.0、
  monthly=0）兩種口徑。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import irr_monthly, load_all, max_drawdown, run_simulation

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

PERIODS = {
    "2006-2015": ((2006, 1), (2015, 12), 120),
    "2016-2026": ((2016, 1), (2026, 12), 132),
}


def idx_of(dates, y, m, first=True):
    di = pd.DatetimeIndex(dates)
    mask = (di.year == y) & (di.month == m)
    ii = np.where(mask)[0]
    return int(ii[0]) if first else int(ii[-1])


def window_irr(dates, values, start_idx, end_idx, n_months):
    """與 analyze.py 相同：每月投入 1 萬、期末領回的年化 IRR。"""
    di = pd.DatetimeIndex(dates)
    sub = di[start_idx:end_idx + 1]
    months = sub.to_period("M")
    firsts = np.concatenate([[True], months[1:] != months[:-1]])
    assert firsts.sum() == n_months, (firsts.sum(), n_months)
    cfs = [-10000.0] * n_months + [float(values[-1])]
    times = list(range(n_months)) + [n_months]
    r_m = irr_monthly(cfs, times)
    return (1 + r_m) ** 12 - 1


def switch_count_in_period(sig, d0, d1):
    """期間內原始訊號切換次數（收盤判定日落在期間內；與前一交易日比較，
    避免期間首日被誤算）。"""
    t = sig["target"].to_numpy(dtype=float)
    prev = np.concatenate([[np.nan], t[:-1]])
    changed = (t != prev)
    m = (sig["date"] >= d0) & (sig["date"] <= d1)
    return int((changed & m.to_numpy()).sum())


def run_period(dates, p1, p2, rc, tgt_eff, si, ei, nm, slippage_bps=None,
               slippage_arr=None):
    """跑一段期間，回傳指標 dict。slippage_bps 與 slippage_arr 二擇一。"""
    kw = {"return_breakdown": True}
    if slippage_arr is not None:
        kw["slippage_arr"] = slippage_arr
    else:
        kw["slippage_bps"] = slippage_bps
    log = []
    kw["trade_log"] = log
    vals, _levs, cost, slip_cost = run_simulation(
        dates, p1, p2, rc, tgt_eff, si, ei, **kw)
    vals_tw, _, _, _ = run_simulation(
        dates, p1, p2, rc, tgt_eff, si, ei, monthly=0.0,
        initial_capital=1.0, **{k: v for k, v in kw.items() if k != "trade_log"})
    # 交易事件統計（只計名目金額 > 0 的再平衡）
    ev = [e for e in log if e["notional"] > 0]
    slips = np.array([e["slip"] for e in ev]) if ev else np.array([])
    notional = np.array([e["notional"] for e in ev]) if ev else np.array([])
    # 事件分類：切換驅動（生效目標當日改變）、月初投入、其餘為偏離驅動
    tgt_w = tgt_eff[si:ei + 1]
    di_w = pd.DatetimeIndex(dates[si:ei + 1])
    months = di_w.to_period("M")
    firsts = np.concatenate([[True], months[1:] != months[:-1]])
    n_switch_ev = n_month_ev = n_drift_ev = 0
    slip_switch, slip_other = [], []
    for e in ev:
        i = e["i"]
        is_switch = i > 0 and abs(tgt_w[i] - tgt_w[i - 1]) > 1e-9
        if is_switch:
            n_switch_ev += 1
            slip_switch.append(e["slip"])
        elif firsts[i]:
            n_month_ev += 1
            slip_other.append(e["slip"])
        else:
            n_drift_ev += 1
            slip_other.append(e["slip"])
    out = {
        "irr_ann": float(window_irr(dates, vals, si, ei, nm)),
        "final": float(vals[-1]),
        "maxdd_account": float(max_drawdown(vals)),
        "maxdd_time_weighted": float(max_drawdown(vals_tw)),
        "cost_fee_tax": float(cost),
        "cost_slippage": float(slip_cost),
        "cost_total": float(cost + slip_cost),
        "rebalance_events": len(ev),
        "rebalance_zero_notional_calls": len(log) - len(ev),
        "rebalance_switch_driven": n_switch_ev,
        "rebalance_monthly": n_month_ev,
        "rebalance_drift_driven": n_drift_ev,
        "total_notional": float(notional.sum()) if len(notional) else 0.0,
    }
    if len(slips):
        out["slip_realized_mean_bps"] = float(slips.mean() * 10000)
        out["slip_realized_median_bps"] = float(np.median(slips) * 10000)
        out["slip_realized_max_bps"] = float(slips.max() * 10000)
        out["slip_realized_value_weighted_bps"] = float(
            slip_cost / notional.sum() * 10000) if notional.sum() > 0 else float("nan")
        out["slip_switch_days_mean_bps"] = float(
            np.mean(slip_switch) * 10000) if slip_switch else float("nan")
        out["slip_other_days_mean_bps"] = float(
            np.mean(slip_other) * 10000) if slip_other else float("nan")
    return out


def main():
    # ---- 載入（lag 1 與 lag 2 各一份生效目標） ----
    tr_df, sig, dates, p1, p2, rc, tgt_lag1 = load_all(exec_lag=1)
    _, _, _, _, _, _, tgt_lag2 = load_all(exec_lag=2)
    di = pd.DatetimeIndex(dates)
    atr = sig["atr"].to_numpy(dtype=float)

    # ---- 測試一校準：係數 c 使 2006–2026 全樣本平均滑價 ≈ 5 bps ----
    mask_cal = (di >= "2006-01-01")
    mean_atr = float(np.nanmean(atr[mask_cal]))
    median_atr = float(np.nanmedian(atr[mask_cal]))
    coeff = 0.0005 / mean_atr
    slip_atr = coeff * atr
    slip_atr = np.where(np.isnan(slip_atr), 0.0005, slip_atr)
    print(f"ATR 2006-2026：平均 {mean_atr*100:.4f}%／中位數 {median_atr*100:.4f}%／"
          f"最大 {np.nanmax(atr[mask_cal])*100:.2f}%")
    print(f"校準係數 c = 0.0005 / {mean_atr:.6f} = {coeff:.6f}，"
          f"即滑價 = {coeff:.4f} × ATR")
    print(f"全樣本平均滑價（依此係數）：{np.mean(slip_atr[mask_cal])*10000:.2f} bps，"
          f"中位數 {np.median(slip_atr[mask_cal])*10000:.2f} bps")

    results = {"atr_calibration": {
        "mean_atr_2006_2026": mean_atr,
        "median_atr_2006_2026": median_atr,
        "max_atr_2006_2026": float(np.nanmax(atr[mask_cal])),
        "coeff": coeff,
        "target_mean_slippage_bps": 5.0,
        "sample_mean_slippage_bps": float(np.mean(slip_atr[mask_cal]) * 10000),
        "sample_median_slippage_bps": float(np.median(slip_atr[mask_cal]) * 10000),
    }}

    variants = [
        ("baseline_fixed5bps_T+1", tgt_lag1, 5.0, None),
        ("A_atr_slippage_T+1", tgt_lag1, None, slip_atr),
        ("B_fixed5bps_T+2", tgt_lag2, 5.0, None),
        ("C_atr_slippage_T+2", tgt_lag2, None, slip_atr),
    ]
    for name, tgt_eff, bps, arr in variants:
        results[name] = {}
        for pname, ((sy, sm), (ey, em), nm) in PERIODS.items():
            si = idx_of(dates, sy, sm, first=True)
            ei = idx_of(dates, ey, em, first=False)
            out = run_period(dates, p1, p2, rc, tgt_eff, si, ei, nm,
                             slippage_bps=bps, slippage_arr=arr)
            out["switches_in_period"] = switch_count_in_period(
                sig, f"{sy}-01-01", f"{ey}-12-31")
            results[name][pname] = out
            print(f"[{name} {pname}] irr={out['irr_ann']*100:.2f}% "
                  f"final={out['final']:,.0f} dd_acct={out['maxdd_account']*100:.2f}% "
                  f"dd_tw={out['maxdd_time_weighted']*100:.2f}% "
                  f"fee_tax={out['cost_fee_tax']:,.0f} slip={out['cost_slippage']:,.0f} "
                  f"rebal={out['rebalance_events']} "
                  f"(switch {out['rebalance_switch_driven']}/monthly "
                  f"{out['rebalance_monthly']}/drift {out['rebalance_drift_driven']})")
            if "slip_realized_mean_bps" in out:
                print(f"    實際滑價：平均 {out['slip_realized_mean_bps']:.2f} bps／"
                      f"中位數 {out['slip_realized_median_bps']:.2f} bps／"
                      f"加權平均 {out['slip_realized_value_weighted_bps']:.2f} bps／"
                      f"最大 {out['slip_realized_max_bps']:.2f} bps／"
                      f"切換日平均 {out['slip_switch_days_mean_bps']:.2f} bps／"
                      f"其他日平均 {out['slip_other_days_mean_bps']:.2f} bps")

    with open(os.path.join(DATA, "stress_tests.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    print("\n已寫入 data/stress_tests.json")

    # ---- 基準重現核對（對 data/slippage_comparison.json 的 5 bps） ----
    stored = json.load(open(os.path.join(DATA, "slippage_comparison.json")))
    print("\n==== 基準重現核對（固定 5 bps、T+1）====")
    for pname in PERIODS:
        got = results["baseline_fixed5bps_T+1"][pname]
        ref = stored[pname]["5bps"]
        print(f"{pname}: irr {got['irr_ann']*100:.4f}% vs {ref['irr_ann']*100:.4f}% "
              f"(差 {got['irr_ann']*100-ref['irr_ann']*100:+.4f}pp) | "
              f"final {got['final']:,.0f} vs {ref['final']:,.0f} | "
              f"dd_acct {got['maxdd_account']*100:.2f}% vs {ref['maxdd_account']*100:.2f}% | "
              f"dd_tw {got['maxdd_time_weighted']*100:.2f}% vs {ref['maxdd_time_weighted']*100:.2f}% | "
              f"slip_cost {got['cost_slippage']:,.0f} vs {ref['cost_slippage']:,.0f}")


if __name__ == "__main__":
    main()
