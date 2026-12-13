"""壓力測試：(一) ATR 連動滑價、(二) 執行再延後一天（T+2）。

與先前 `stress_tests.py`（2026-12-13 04:42）的差別與修正：
- 先前版本滑價用的是「執行日當天收盤的 ATR」，本程式改為任務規定的
  「執行前一日收盤已知的 ATR」：執行日 E 的滑價 = c × ATR[E-1]。
  ATR[E] 含當日開高低收，執行前並不可得，用它等於偷看當日波動。
- 先前版本只有一個 ATR 係數（校準至平均 5 bps）；本程式測三個係數，
  平均滑價約 5／10／20 bps，並附「固定 5 bps ＋ ATR 比例」寫法。
- 補上年度拆解（哪幾年造成 lag 影響）與逐筆切換歸因（延後一天的
  額外一日報酬），以及每月投入時點的正確性檢查。

方法定義（全部寫死在程式裡，可重現）：
- 滑價（主推）：slip(E) = c × ATR(E-1)，ATR 為 signal.csv 的對數 ATR
  （14 天 TR 平均）。係數以 2006–2026 全樣本 ATR 平均 1.3752% 校準：
  c5 = 0.0005/mean ≈ 0.03636（平均約 5 bps）、c10 ≈ 0.07272（約 10 bps）、
  c20 ≈ 0.14544（約 20 bps）。ATR 前 13 天為 NaN，以首個有效值補齊
  （只影響 2005 年，本測試期間自 2006 年起）。
- 滑價（附錄）：slip(E) = 5 bps ＋ c5 × ATR(E-1)，平均約 10 bps，
  用來對照「固定底＋波動加成」與純比例寫法的差別。
- 執行延後：load_all(exec_lag=1) 為現行 T+1 收盤成交；exec_lag=2 為
  T+2 收盤成交。訊號判定邏輯不變，只有生效目標陣列右移。每月投入
  的現金仍在每月第一個交易日入帳、當日收盤按「當日已生效的目標」
  （訊號已延遲 lag 日）投資，絕不提前投入，也不用延遲日之後才
  知道的訊號；切換驅動的再平衡同樣只在生效日執行。
- 指標口徑與 REPORT.md 第 8.1 節一致：年化 IRR 為每月投入 1 萬帳戶、
  期末價值、最大回撤分每月投入帳戶與時間加權（initial_capital=1.0、
  monthly=0）兩種口徑。定期定額（1.0 倍）用同一滑價模式作對照。

產出：data/stress_test.json（全部數字）、data/stress_test.csv
（情境×期間對照表）。
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backtest import (atr_linked_slippage, irr_monthly, load_all,
                      max_drawdown, run_simulation)

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

PERIODS = {
    "2006-2015": ((2006, 1), (2015, 12), 120),
    "2016-2026": ((2016, 1), (2026, 12), 132),
}
MONTHLY = 10000.0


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
    cfs = [-MONTHLY] * n_months + [float(values[-1])]
    times = list(range(n_months)) + [n_months]
    r_m = irr_monthly(cfs, times)
    return (1 + r_m) ** 12 - 1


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
        initial_capital=1.0,
        **{k: v for k, v in kw.items() if k != "trade_log"})
    ev = [e for e in log if e["notional"] > 0]
    slips = np.array([e["slip"] for e in ev]) if ev else np.array([])
    notional = np.array([e["notional"] for e in ev]) if ev else np.array([])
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
    tr_df, sig, dates, p1, p2, rc, tgt_lag1 = load_all(exec_lag=1)
    _, _, _, _, _, _, tgt_lag2 = load_all(exec_lag=2)
    di = pd.DatetimeIndex(dates)
    atr = sig["atr"].to_numpy(dtype=float)

    # ---- ATR 前一日陣列：slip(E) 用 ATR(E-1)，絕不用 ATR(E) ----
    # 實作在 backtest.atr_linked_slippage；此處只做驗證：
    # 係數陣列第 i 筆確實等於 c × ATR[i-1]。
    atr_filled_check = np.where(np.isfinite(atr), atr,
                                float(atr[pd.notna(atr)][0]))
    atr_prev_check = np.concatenate([[atr_filled_check[0]], atr_filled_check[:-1]])
    assert np.allclose(atr_linked_slippage(atr, 1.0)[1:], atr_prev_check[1:]), \
        "ATR 前一日陣列錯誤"

    mask_cal = (di >= "2006-01-01")
    mean_atr = float(np.nanmean(atr[mask_cal]))
    median_atr = float(np.nanmedian(atr[mask_cal]))
    max_atr = float(np.nanmax(atr[mask_cal]))
    coeff = {
        "c5": 0.0005 / mean_atr,    # 平均約 5 bps
        "c10": 0.0010 / mean_atr,   # 平均約 10 bps
        "c20": 0.0020 / mean_atr,   # 平均約 20 bps
    }
    slip_atr = {k: atr_linked_slippage(atr, c) for k, c in coeff.items()}
    slip_fixed5_plus_atr5 = atr_linked_slippage(atr, coeff["c5"], base_bps=5.0)
    print(f"ATR 2006-2026：平均 {mean_atr*100:.4f}%／中位數 {median_atr*100:.4f}%／"
          f"最大 {max_atr*100:.2f}%")
    for k, c in coeff.items():
        print(f"係數 {k} = {c:.6f}，全樣本平均滑價 "
              f"{np.mean(slip_atr[k][mask_cal])*10000:.2f} bps，"
              f"中位數 {np.median(slip_atr[k][mask_cal])*10000:.2f} bps，"
              f"最大 {np.max(slip_atr[k][mask_cal])*10000:.2f} bps")
    print(f"附錄固定 5bps＋ATR 比例：全樣本平均滑價 "
          f"{np.mean(slip_fixed5_plus_atr5[mask_cal])*10000:.2f} bps")

    results = {
        "method": {
            "atr_slippage": "slip(E) = c * ATR(E-1)，ATR 為 signal.csv 對數 ATR，"
                            "執行前一日收盤已知，絕不用執行日當天 ATR",
            "atr_mean_2006_2026": mean_atr,
            "atr_median_2006_2026": median_atr,
            "atr_max_2006_2026": max_atr,
            "coeff": coeff,
            "appendix": "slip(E) = 0.0005 + c5 * ATR(E-1)",
            "execution_lag": "lag1 = T+1 收盤成交（現行），lag2 = T+2 收盤成交；"
                             "訊號判定不變，每月投入現金仍在每月第一個交易日入帳，"
                             "當日收盤按當日已生效目標投資",
            "note": "先前 stress_tests.py 用執行日當天 ATR，本程式已修正為前一日 ATR，"
                    "該版數字見 STRESS_TESTS.md，僅供參考，不採為結論",
        },
        "scenarios": {},
    }
    one = np.full(len(dates), 1.0)  # 定期定額

    # 情境：(名稱, lag 目標, 固定 bps 或 None, 滑價陣列或 None, 說明)
    scenarios = [
        ("base_lag1_fixed0", tgt_lag1, 0.0, None, "現行 T+1，固定 0 bps"),
        ("base_lag1_fixed5", tgt_lag1, 5.0, None, "現行 T+1，固定 5 bps（基準）"),
        ("base_lag1_fixed10", tgt_lag1, 10.0, None, "現行 T+1，固定 10 bps"),
        ("atr5_lag1", tgt_lag1, None, slip_atr["c5"], "T+1，ATR 連動平均約 5 bps"),
        ("atr10_lag1", tgt_lag1, None, slip_atr["c10"], "T+1，ATR 連動平均約 10 bps"),
        ("atr20_lag1", tgt_lag1, None, slip_atr["c20"], "T+1，ATR 連動平均約 20 bps"),
        ("fixed5_plus_atr5_lag1", tgt_lag1, None, slip_fixed5_plus_atr5,
         "T+1，附錄：固定 5 bps ＋ ATR 比例（平均約 10 bps）"),
        ("lag2_fixed0", tgt_lag2, 0.0, None, "T+2，固定 0 bps（隔離 lag 效應）"),
        ("lag2_fixed5", tgt_lag2, 5.0, None, "T+2，固定 5 bps"),
        ("lag2_atr10", tgt_lag2, None, slip_atr["c10"], "T+2，ATR 連動平均約 10 bps"),
    ]
    rows_csv = []
    for name, tgt_eff, bps, arr, desc in scenarios:
        results["scenarios"][name] = {"description": desc}
        for pname, ((sy, sm), (ey, em), nm) in PERIODS.items():
            si = idx_of(dates, sy, sm, first=True)
            ei = idx_of(dates, ey, em, first=False)
            out = run_period(dates, p1, p2, rc, tgt_eff, si, ei, nm,
                             slippage_bps=bps, slippage_arr=arr)
            # 同情境的定期定額對照（同一滑價模式；lag 對常數目標無影響）
            dca = run_period(dates, p1, p2, rc, one, si, ei, nm,
                             slippage_bps=bps, slippage_arr=arr)
            out["dca_irr_ann"] = dca["irr_ann"]
            out["dca_final"] = dca["final"]
            results["scenarios"][name][pname] = out
            rows_csv.append({
                "scenario": name, "lag": 2 if tgt_eff is tgt_lag2 else 1,
                "slip_mode": desc, "period": pname,
                "irr_ann": out["irr_ann"], "final": out["final"],
                "maxdd_account": out["maxdd_account"],
                "maxdd_time_weighted": out["maxdd_time_weighted"],
                "cost_fee_tax": out["cost_fee_tax"],
                "cost_slippage": out["cost_slippage"],
                "cost_total": out["cost_total"],
                "slip_mean_bps": out.get("slip_realized_mean_bps"),
                "slip_vw_bps": out.get("slip_realized_value_weighted_bps"),
                "slip_switch_days_bps": out.get("slip_switch_days_mean_bps"),
                "slip_other_days_bps": out.get("slip_other_days_mean_bps"),
                "rebalance_events": out["rebalance_events"],
                "dca_irr_ann": dca["irr_ann"],
            })
            print(f"[{name} {pname}] irr={out['irr_ann']*100:.2f}% "
                  f"(DCA {dca['irr_ann']*100:.2f}%) final={out['final']:,.0f} "
                  f"dd_acct={out['maxdd_account']*100:.2f}% "
                  f"dd_tw={out['maxdd_time_weighted']*100:.2f}% "
                  f"slip={out['cost_slippage']:,.0f} "
                  f"slip_mean={out.get('slip_realized_mean_bps', float('nan')):.2f}bps "
                  f"switch={out.get('slip_switch_days_mean_bps', float('nan')):.2f}bps "
                  f"other={out.get('slip_other_days_mean_bps', float('nan')):.2f}bps",
                  flush=True)

    # ---- 年度拆解：lag1 vs lag2，時間加權連續帳戶 2006–2026 ----
    si_c = idx_of(dates, 2006, 1, first=True)
    ei_c = len(dates) - 1
    tw = {}
    for label, tgt_eff in (("lag1_fixed5", tgt_lag1), ("lag2_fixed5", tgt_lag2)):
        vals, _, _, _ = run_simulation(
            dates, p1, p2, rc, tgt_eff, si_c, ei_c, monthly=0.0,
            initial_capital=1.0, slippage_bps=5.0, return_breakdown=True)
        tw[label] = vals
    tr_close = tr_df["tr_close"].to_numpy(dtype=float)
    r_tr = np.concatenate([[0.0], tr_close[1:] / tr_close[:-1] - 1.0])
    annual = {}
    for y in range(2006, 2027):
        e_y = idx_of(dates, y, 12, first=False)
        s_y = idx_of(dates, y - 1, 12, first=False) if y > 2006 else si_c
        # 年度報酬：該年年底帳戶值 / 上年年底帳戶值 - 1（整筆投入口徑）
        v1 = tw["lag1_fixed5"][e_y - si_c] / tw["lag1_fixed5"][s_y - si_c] - 1 if y > 2006 else float("nan")
        v2 = tw["lag2_fixed5"][e_y - si_c] / tw["lag2_fixed5"][s_y - si_c] - 1 if y > 2006 else float("nan")
        annual[str(y)] = {
            "lag1_tw_return": float(v1),
            "lag2_tw_return": float(v2),
            "diff_pp": float((v2 - v1) * 100) if y > 2006 else float("nan"),
            "index_tr_return": float(np.prod(1 + r_tr[(di.year == y)]) - 1),
        }
    results["annual_lag_comparison"] = annual
    print("\n==== 年度拆解（時間加權，lag2 − lag1，百分點）====")
    for y, a in annual.items():
        if y == "2006":
            continue
        print(f"{y}: lag1 {a['lag1_tw_return']*100:+.2f}% lag2 "
              f"{a['lag2_tw_return']*100:+.2f}% 差 {a['diff_pp']:+.2f}pp "
              f"（指數 {a['index_tr_return']*100:+.2f}%）")

    # ---- 切換歸因：延後一天的額外一日報酬 ----
    # 訊號切換日 T（raw target 改變），E1=T+1、E2=T+2 為下兩個交易日。
    # lag2 在 E2 當天仍持舊倍數，lag1 已持新倍數；當日報酬差 ≈
    # (L_old − L_new) × 當日報酬指數報酬（未計成本的一階近似）。
    raw_tgt = sig["target"].to_numpy(dtype=float)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    attrib = []
    for i in range(1, len(dates)):
        if np.isnan(raw_tgt[i]) or np.isnan(raw_tgt[i - 1]):
            continue
        if abs(raw_tgt[i] - raw_tgt[i - 1]) < 1e-9:
            continue
        if i + 2 >= len(dates):
            continue
        if dates[i] < np.datetime64("2006-01-01"):
            continue
        r_extra = float(r_tr[i + 2])  # E2 當日報酬指數報酬
        contrib = float((raw_tgt[i - 1] - raw_tgt[i]) * r_extra)
        attrib.append({
            "signal_date": str(pd.Timestamp(dates[i]).date()),
            "from_target": float(raw_tgt[i - 1]),
            "to_target": float(raw_tgt[i]),
            "exec_lag1_date": str(pd.Timestamp(dates[i + 1]).date()),
            "exec_lag2_date": str(pd.Timestamp(dates[i + 2]).date()),
            "extra_day_tr_return": r_extra,
            "approx_contrib": contrib,
        })
    attrib_sorted = sorted(attrib, key=lambda r: abs(r["approx_contrib"]), reverse=True)
    results["switch_attribution"] = {
        "n_switches": len(attrib),
        "sum_approx_contrib": float(sum(a["approx_contrib"] for a in attrib)),
        "top_by_abs": attrib_sorted[:10],
        "all": attrib,
    }
    print(f"\n切換歸因：2006–2026 共 {len(attrib)} 次切換，"
          f"延後一日的一階近似總貢獻 {sum(a['approx_contrib'] for a in attrib)*100:+.2f}%")
    for a in attrib_sorted[:10]:
        print(f"  {a['signal_date']} {a['from_target']}→{a['to_target']} "
              f"額外日報酬 {a['extra_day_tr_return']*100:+.2f}% "
              f"近似貢獻 {a['approx_contrib']*100:+.2f}%")

    # ---- 時點正確性檢查 ----
    # (1) 2026-11-06 切換（1.5→0.5）：lag1 應在 11-09 已降倍數，lag2 應在 11-10 才降。
    si_n = idx_of(dates, 2026, 11, first=True)
    ei_n = len(dates) - 1
    checks = {}
    for label, tgt_eff in (("lag1", tgt_lag1), ("lag2", tgt_lag2)):
        vals, levs, _, _ = run_simulation(
            dates, p1, p2, rc, tgt_eff, si_n, ei_n, monthly=MONTHLY,
            slippage_bps=5.0, return_breakdown=True)
        dmap = {str(pd.Timestamp(d).date()): float(levs[j])
                for j, d in enumerate(dates[si_n:ei_n + 1])}
        checks[label] = {k: dmap[k] for k in
                         ("2026-11-06", "2026-11-09", "2026-11-10")
                         if k in dmap}
    results["timing_checks"] = {
        "switch_2026_11_06_leverage": checks,
        "note": "每月投入：現金在每月第一個交易日入帳、當日收盤按當日已生效"
                "目標投資；生效目標已右移 lag 日，絕不用延遲日之後才知道的訊號，"
                "也不會在入帳日前投資。",
    }
    print(f"\n時點檢查 2026-11-06 切換實際倍數：{checks}")

    with open(os.path.join(DATA, "stress_test.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=float)
    pd.DataFrame(rows_csv).to_csv(os.path.join(DATA, "stress_test.csv"), index=False)
    print("\n已寫入 data/stress_test.json、data/stress_test.csv")

    # ---- 基準重現核對（固定 5 bps、T+1） ----
    stored = json.load(open(os.path.join(DATA, "slippage_comparison.json")))
    print("\n==== 基準重現核對（固定 5 bps、T+1）====")
    for pname in PERIODS:
        got = results["scenarios"]["base_lag1_fixed5"][pname]
        ref = stored[pname]["5bps"]
        print(f"{pname}: irr {got['irr_ann']*100:.4f}% vs {ref['irr_ann']*100:.4f}% "
              f"(差 {got['irr_ann']*100-ref['irr_ann']*100:+.4f}pp) | "
              f"final {got['final']:,.0f} vs {ref['final']:,.0f} | "
              f"dd_acct {got['maxdd_account']*100:.2f}% vs {ref['maxdd_account']*100:.2f}% | "
              f"dd_tw {got['maxdd_time_weighted']*100:.2f}% vs {ref['maxdd_time_weighted']*100:.2f}% | "
              f"slip_cost {got['cost_slippage']:,.0f} vs {ref['cost_slippage']:,.0f}")


if __name__ == "__main__":
    main()
