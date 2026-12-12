"""追蹤誤差檢查：合成 1 倍／正 2 價格序列 vs 實際 ETF 還原股價。

- 合成 1 倍：報酬指數日報酬 − 0.2%/252（與 backtest.py 相同定義）
- 合成正 2：2×報酬指數日報酬 − 1%/252 − 1.16%/252
- 實際：Yahoo 0050.TW / 00631L.TW 的 adjclose（已還原配息與分割）
  注意 0050 追蹤台灣 50、報酬指數追蹤加權指數，兩者本來就有指數差異；
  這裡量的是「合成報酬」與「實際可買到的 ETF」之間的差距。
"""
import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/workspace/backtest/taiex-channel")
DATA = os.path.join(BASE, "data")


def cumret(series, start, end):
    s = series.loc[start:end]
    return float(s.iloc[-1] / s.iloc[0] - 1), len(s)


def main():
    tr = pd.read_csv(os.path.join(DATA, "tr_index.csv"), parse_dates=["date"])
    tr = tr.set_index("date")
    r_tr = tr["tr_close"].pct_change().fillna(0.0)
    p1 = 100 * (1 + r_tr - 0.002 / 252).cumprod()
    p2 = 100 * (1 + 2 * r_tr - 0.01 / 252 - 0.0116 / 252).cumprod()
    p1.name = "synth_1x"
    p2.name = "synth_2x"

    out = {}
    for code, fn, synth, start in (
        ("0050", "etf_0050.csv", p1, "2009-01-02"),
        ("00631L", "etf_00631L.csv", p2, "2014-10-31"),
    ):
        etf = pd.read_csv(os.path.join(DATA, fn), parse_dates=["date"])
        etf = etf.set_index("date")["adjclose"]
        common = synth.index.intersection(etf.index)
        common = common[common >= pd.Timestamp(start)]
        s = synth.loc[common]
        e = etf.loc[common]
        # 以共同起始日為基準 100
        s_n = s / s.iloc[0] * 100
        e_n = e / e.iloc[0] * 100
        n_years = (common[-1] - common[0]).days / 365.25
        ann_s = (s_n.iloc[-1] / 100) ** (1 / n_years) - 1
        ann_e = (e_n.iloc[-1] / 100) ** (1 / n_years) - 1
        # 年化追蹤差異（實際 − 合成）
        out[code] = {
            "start": str(common[0].date()), "end": str(common[-1].date()),
            "years": round(n_years, 2),
            "synth_cumret": float(s_n.iloc[-1] / 100 - 1),
            "etf_cumret": float(e_n.iloc[-1] / 100 - 1),
            "synth_ann": float(ann_s), "etf_ann": float(ann_e),
            "ann_gap_pp": float((ann_e - ann_s) * 100),
            "final_ratio_etf_over_synth": float(e_n.iloc[-1] / s_n.iloc[-1]),
        }
        print(f"{code}: {common[0].date()}→{common[-1].date()} ({n_years:.1f}年) "
              f"合成年化 {ann_s*100:.2f}% / 實際年化 {ann_e*100:.2f}% / "
              f"差距 {((ann_e-ann_s)*100):+.2f}pp / 期末比值 {e_n.iloc[-1]/s_n.iloc[-1]:.3f}")
    import json
    with open(os.path.join(DATA, "tracking_check.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
