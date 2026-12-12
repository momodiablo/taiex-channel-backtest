"""回測主程式：通道策略 vs 定期定額。

資產（合成價格序列，以報酬指數為基礎）：
- 1 倍 ETF：日報酬 = 報酬指數日報酬 − 0.2%/252（管理費）
- 正 2 ETF：日報酬 = 2×報酬指數日報酬 − 1%/252（現金利率）− 1.16%/252（費用）
- 現金：日報酬 = 1%/252

執行規則（依筆記）：
- 訊號以收盤判定，下一個交易日收盤成交。
- 每月第一個交易日投入 10,000 元，順便調回目標倍數。
- 平時實際倍數偏離目標超過 0.1 才再平衡（收盤檢查，下一個交易日收盤執行）。
- 成本：買賣手續費 0.1425%，賣出另加證交稅 0.1%。
- 目標倍數 1.5 = 50% 0050 + 50% 00631L；0.5 = 50% 0050 + 50% 現金。
"""
import os

import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/workspace/backtest/taiex-channel")
DATA = os.path.join(BASE, "data")

COMM = 0.001425   # 手續費
TAX = 0.001       # 賣出證交稅
FEE_1X = 0.002     # 1 倍 ETF 年管理費
FEE_2X = 0.0116    # 正 2 年費用
CASH_RATE = 0.01   # 現金年息
TD = 252           # 年交易日


# ------------------------------------------------------------------ 報酬指數
def build_tr_series():
    twii = pd.read_csv(os.path.join(DATA, "twii_ohlc.csv"), parse_dates=["date"])
    twii = twii.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
    tr_raw = pd.read_csv(os.path.join(DATA, "tr_index_raw.csv"), parse_dates=["date"])
    tr_raw = tr_raw[tr_raw["tr_close"].notna() & (tr_raw["tr_close"] != "FAILED")]
    tr_raw["tr_close"] = tr_raw["tr_close"].astype(float)
    tr_map = dict(zip(tr_raw["date"], tr_raw["tr_close"]))

    # 年底錨點（2004-2008，來源見 fetch_data.py）
    anchors = {
        2004: 6478.80, 2005: 7187.69, 2006: 8944.43,
        2007: 10062.16, 2008: 5728.51,
    }
    price_prev_year_end = {2004: 6139.69}  # 2004 年底價格指數

    twii["year"] = twii["date"].dt.year
    tr = np.full(len(twii), np.nan)
    # 2005-2008：以價格指數日報酬 × 每年固定股利加成還原，校準至年底錨點
    for y in (2005, 2006, 2007, 2008):
        idx = np.where(twii["year"].to_numpy() == y)[0]
        p = twii["close"].to_numpy()
        p_start = price_prev_year_end[y - 1] if y == 2005 else p[idx[0] - 1]
        price_ratio = p[idx[-1]] / p_start
        tr_ratio = anchors[y] / anchors[y - 1]
        g = (tr_ratio / price_ratio) ** (1.0 / len(idx)) - 1.0
        prev_tr = anchors[y - 1]
        prev_p = p_start
        for i in idx:
            tr[i] = prev_tr * (p[i] / prev_p) * (1 + g)
            prev_tr, prev_p = tr[i], p[i]
        price_prev_year_end[y] = p[idx[-1]]
    # 2009 起用證交所 MI_INDEX 實值
    for i, d in enumerate(twii["date"]):
        if d.year >= 2009 and d in tr_map:
            tr[i] = tr_map[d]
    # 補缺口（2009-01-02 若證交所當日無回應）：以前一日 TR × 價格報酬近似
    for i in range(1, len(twii)):
        if np.isnan(tr[i]):
            tr[i] = tr[i - 1] * (twii["close"].iloc[i] / twii["close"].iloc[i - 1])
    out = twii[["date"]].copy()
    out["price_close"] = twii["close"]
    out["tr_close"] = tr
    out.to_csv(os.path.join(DATA, "tr_index.csv"), index=False)
    return out


# ------------------------------------------------------------------ 價格序列
def build_price_series(tr_df):
    r_tr = tr_df["tr_close"].to_numpy(dtype=float)
    r_tr = np.concatenate([[0.0], r_tr[1:] / r_tr[:-1] - 1.0])
    r1 = r_tr - FEE_1X / TD
    r2 = 2.0 * r_tr - CASH_RATE / TD - FEE_2X / TD
    rc = CASH_RATE / TD
    p1 = 100.0 * np.cumprod(1.0 + r1)
    p2 = 100.0 * np.cumprod(1.0 + r2)
    return p1, p2, rc, r_tr


def weights(t):
    """目標倍數 → (1 倍權重, 正 2 權重)，其餘為現金。"""
    if abs(t - 1.5) < 1e-9:
        return 0.5, 0.5
    if abs(t - 0.5) < 1e-9:
        return 0.5, 0.0
    if abs(t - 1.0) < 1e-9:
        return 1.0, 0.0
    if abs(t - 1.18) < 1e-9:
        return 0.82, 0.18
    raise ValueError(f"unknown target {t}")


# ------------------------------------------------------------------ 模擬器
def run_simulation(dates, p1, p2, rc, target_eff, start_idx, end_idx,
                   monthly=10000.0):
    """target_eff: 每日收盤後生效的目標倍數（已是「前一日訊號」的陣列）。
    回傳每日帳戶價值、每日實際倍數、總交易成本。"""
    n = end_idx - start_idx + 1
    dates = dates[start_idx:end_idx + 1]
    p1 = p1[start_idx:end_idx + 1]
    p2 = p2[start_idx:end_idx + 1]
    tgt = target_eff[start_idx:end_idx + 1]
    # 月份的第一個交易日
    months = pd.DatetimeIndex(dates).to_period("M")
    first_of_month = np.concatenate([[True], months[1:] != months[:-1]])

    u1 = 0.0
    u2 = 0.0
    cash = 0.0
    values = np.zeros(n)
    levs = np.zeros(n)
    total_cost = 0.0
    pending = False  # 明日收盤需再平衡

    def rebalance(tot, w1, w2):
        nonlocal u1, u2, cash, total_cost
        v1 = u1 * p1[i]
        v2 = u2 * p2[i]
        d1 = w1 * tot - v1
        d2 = w2 * tot - v2
        # 先賣
        for d, is2 in ((d1, False), (d2, True)):
            if d < 0:
                sell_val = -d
                net = sell_val * (1 - COMM - TAX)
                total_cost += sell_val * (COMM + TAX)
                if is2:
                    u2 -= sell_val / p2[i]
                else:
                    u1 -= sell_val / p1[i]
                cash += net
        # 後買（現金不足時按比例買滿）
        for d, is2 in ((d1, False), (d2, True)):
            if d > 0:
                cost = d * (1 + COMM)
                if cost > cash:
                    d = cash / (1 + COMM)
                    cost = cash
                total_cost += d * COMM
                if is2:
                    u2 += d / p2[i]
                else:
                    u1 += d / p1[i]
                cash -= cost

    for i in range(n):
        if i > 0:
            cash *= (1 + rc)
        v1 = u1 * p1[i]
        v2 = u2 * p2[i]
        tot = v1 + v2 + cash
        t = tgt[i]
        if first_of_month[i]:
            cash += monthly
            tot += monthly
            # 投入後立即調回目標倍數
            w1, w2 = weights(t)
            rebalance(tot, w1, w2)
            pending = False
        elif pending:
            w1, w2 = weights(t)
            rebalance(tot, w1, w2)
            pending = False
        # 記錄
        v1 = u1 * p1[i]
        v2 = u2 * p2[i]
        tot = v1 + v2 + cash
        values[i] = tot
        levs[i] = (v1 + 2 * v2) / tot if tot > 0 else 0.0
        # 檢查偏離（訊號改變已透過 target 變動處理：隔日 pending）
        if i + 1 < n:
            t_next = tgt[i + 1]
            if abs(t_next - t) > 1e-9:
                pending = True
            elif abs(levs[i] - t) > 0.1:
                pending = True
    return values, levs, total_cost


# ------------------------------------------------------------------ 指標
def irr_monthly(cfs, times):
    """cfs: 現金流（負=投入，正=領回）；times: 以月為單位的時點。回傳月 IRR。"""
    def npv(r):
        return sum(cf / (1 + r) ** t for cf, t in zip(cfs, times))
    lo, hi = -0.9, 5.0
    flo, fhi = npv(lo), npv(hi)
    if flo * fhi > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        fm = npv(mid)
        if abs(fm) < 1e-10:
            return mid
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return (lo + hi) / 2


def max_drawdown(values):
    peak = np.maximum.accumulate(values)
    dd = np.where(peak > 0, values / peak - 1.0, 0.0)
    return dd.min()


def load_all():
    tr_df = pd.read_csv(os.path.join(DATA, "tr_index.csv"), parse_dates=["date"])
    sig = pd.read_csv(os.path.join(DATA, "signal.csv"), parse_dates=["date"])
    assert (tr_df["date"] == sig["date"]).all()
    p1, p2, rc, r_tr = build_price_series(tr_df)
    dates = tr_df["date"].to_numpy()
    # 生效目標：訊號以收盤判定，下一個交易日收盤成交 → 目標陣列右移一日
    tgt_raw = sig["target"].to_numpy(dtype=float)
    tgt_eff = np.concatenate([[tgt_raw[0]], tgt_raw[:-1]])
    return tr_df, sig, dates, p1, p2, rc, tgt_eff
