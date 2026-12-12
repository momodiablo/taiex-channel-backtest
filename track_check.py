"""追蹤誤差檢查（以證交所 STOCK_DAY 官方收盤價為準）。

- 00631L：不配息，價格即總報酬；2026-03-31 完成 1 拆 22，
  分割前收盤價除以 22 還原。與合成正 2（2×報酬指數 − 現金利率 − 1.16%）
  比較。
- 0050：STOCK_DAY 收盤價不含股息，與合成 1 倍「價格版」
  （價格指數報酬 − 0.2% 管理費）比較；另列合成 1 倍「含息版」作參考，
  兩者之差即股息因素。
"""
import json
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")


def main():
    tr = pd.read_csv(os.path.join(DATA, "tr_index.csv"), parse_dates=["date"])
    tr = tr.set_index("date")
    r_tr = tr["tr_close"].pct_change().fillna(0.0)
    r_pr = tr["price_close"].pct_change().fillna(0.0)
    synth_2x = 100 * (1 + 2 * r_tr - 0.01 / 252 - 0.0116 / 252).cumprod()
    synth_1x_tr = 100 * (1 + r_tr - 0.002 / 252).cumprod()
    synth_1x_pr = 100 * (1 + r_pr - 0.002 / 252).cumprod()

    out = {}
    # ---- 00631L
    e = pd.read_csv(os.path.join(DATA, "twse_00631L.csv"), parse_dates=["date"])
    e = e.set_index("date")["close"]
    e_adj = e.copy()
    e_adj[e_adj.index < "2026-03-31"] = e_adj[e_adj.index < "2026-03-31"] / 22.0
    common = synth_2x.index.intersection(e_adj.index)
    common = common[common >= "2014-10-31"]
    s = synth_2x.loc[common] / synth_2x.loc[common].iloc[0] * 100
    a = e_adj.loc[common] / e_adj.loc[common].iloc[0] * 100
    yrs = (common[-1] - common[0]).days / 365.25
    ann_s = (s.iloc[-1] / 100) ** (1 / yrs) - 1
    ann_a = (a.iloc[-1] / 100) ** (1 / yrs) - 1
    out["00631L"] = {
        "start": str(common[0].date()), "end": str(common[-1].date()),
        "years": round(yrs, 2),
        "synth_ann": float(ann_s), "etf_ann": float(ann_a),
        "ann_gap_pp": float((ann_a - ann_s) * 100),
        "final_ratio_etf_over_synth": float(a.iloc[-1] / s.iloc[-1]),
        "synth_cumret": float(s.iloc[-1] / 100 - 1),
        "etf_cumret": float(a.iloc[-1] / 100 - 1),
    }
    print(f"00631L {common[0].date()}→{common[-1].date()} ({yrs:.1f}年)："
          f"合成年化 {ann_s*100:.2f}% / 實際年化 {ann_a*100:.2f}% / "
          f"差距 {(ann_a-ann_s)*100:+.2f}pp / 期末比值 {a.iloc[-1]/s.iloc[-1]:.3f}")
    # ---- 0050（價格版；2025-06-18 完成 1 拆 4，分割前收盤價除以 4 還原）
    e5 = pd.read_csv(os.path.join(DATA, "twse_0050.csv"), parse_dates=["date"])
    e5 = e5.set_index("date")["close"]
    e5_adj = e5.copy()
    e5_adj[e5_adj.index < "2025-06-18"] = e5_adj[e5_adj.index < "2025-06-18"] / 4.0
    e5 = e5_adj
    common5 = synth_1x_pr.index.intersection(e5.index)
    s5 = synth_1x_pr.loc[common5] / synth_1x_pr.loc[common5].iloc[0] * 100
    a5 = e5.loc[common5] / e5.loc[common5].iloc[0] * 100
    yrs5 = (common5[-1] - common5[0]).days / 365.25
    ann_s5 = (s5.iloc[-1] / 100) ** (1 / yrs5) - 1
    ann_a5 = (a5.iloc[-1] / 100) ** (1 / yrs5) - 1
    out["0050_price_basis"] = {
        "start": str(common5[0].date()), "end": str(common5[-1].date()),
        "years": round(yrs5, 2),
        "synth_ann": float(ann_s5), "etf_ann": float(ann_a5),
        "ann_gap_pp": float((ann_a5 - ann_s5) * 100),
        "final_ratio_etf_over_synth": float(a5.iloc[-1] / s5.iloc[-1]),
    }
    print(f"0050(價格，不含息) {common5[0].date()}→{common5[-1].date()} ({yrs5:.1f}年)："
          f"合成年化 {ann_s5*100:.2f}% / 實際年化 {ann_a5*100:.2f}% / "
          f"差距 {(ann_a5-ann_s5)*100:+.2f}pp / 期末比值 {a5.iloc[-1]/s5.iloc[-1]:.3f}")
    # 0050 含息版參考：合成 1 倍(TR)同期年化
    s5tr = synth_1x_tr.loc[common5] / synth_1x_tr.loc[common5].iloc[0] * 100
    ann_s5tr = (s5tr.iloc[-1] / 100) ** (1 / yrs5) - 1
    out["0050_synth_1x_tr_ann"] = float(ann_s5tr)
    print(f"0050 同期合成 1 倍(含息)年化 {ann_s5tr*100:.2f}%（與價格版之差即股息因素）")
    with open(os.path.join(DATA, "tracking_check.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
