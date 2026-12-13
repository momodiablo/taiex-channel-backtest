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
- 滑價（2026-12-13 新增，預設 5 bps＝0.05%，參考家豪 global-market-lab
  引擎預設）：買進價＝收盤價×(1+滑價)，賣出價＝收盤價×(1−滑價)；
  滑價成本與手續費／稅分開統計。slippage_bps=0 時與舊版一致。
- 目標倍數 1.5 = 50% 0050 + 50% 00631L；0.5 = 50% 0050 + 50% 現金。
"""
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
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


def atr_linked_slippage(atr, coeff, base_bps=0.0):
    """ATR 連動滑價陣列（2026-12-13 壓力測試用，見 REPORT.md 第 9 節）。

    slip(E) = base_bps/10000 + coeff × ATR(E-1)。
    關鍵：用執行前一日收盤已知的 ATR(E-1)，絕不用執行日當天 ATR(E)，
    ATR(E) 含當日開高低收，執行前並不可得。ATR 前 13 天為 NaN，以
    首個有效 ATR 補齊（只影響 2005 年）。
    coeff 校準例：2006–2026 ATR 平均 0.013752 時，coeff=0.03636 使
    平均滑價約 5 bps、0.07272 約 10 bps、0.14544 約 20 bps。
    回傳與 atr 等長的每日滑價比率陣列，可直接傳給 run_simulation
    的 slippage_arr 參數。
    """
    atr = np.asarray(atr, dtype=float)
    finite = np.isfinite(atr)
    first_valid = float(atr[finite][0]) if finite.any() else 0.01
    atr_filled = np.where(finite, atr, first_valid)
    atr_prev = np.concatenate([[atr_filled[0]], atr_filled[:-1]])
    return float(base_bps) / 10000.0 + float(coeff) * atr_prev


# ------------------------------------------------------------------ 模擬器
def run_simulation(dates, p1, p2, rc, target_eff, start_idx, end_idx,
                   monthly=10000.0, slippage_bps=5.0, initial_capital=0.0,
                   return_breakdown=False, slippage_arr=None, trade_log=None):
    """target_eff: 每日收盤後生效的目標倍數（已是「前一日訊號」的陣列）。
    回傳每日帳戶價值、每日實際倍數、總交易成本（手續費＋稅）。
    slippage_bps: 滑價（基點），買進價＝收盤×(1+滑價)，賣出價＝收盤×(1−滑價)。
    initial_capital: 窗口起始已投入本金（預設 0，每月投入模式）；設為 1.0 且
      monthly=0 時即為整筆投入（時間加權）口徑，用來算時間加權最大回撤。
    return_breakdown=True 時多回傳總滑價成本（第 4 個值）。
    slippage_arr: 變體參數（新增，不影響預設行為）。若給定，為與 dates 等長的
      每日滑價比率陣列，當日再平衡改用該日滑價，忽略 slippage_bps。
    trade_log: 變體參數（新增）。若給定為 list，每次再平衡 append 一筆
      {"i": 窗口內索引, "slip": 當日滑價比率, "notional": 交易名目金額}。"""
    n = end_idx - start_idx + 1
    dates = dates[start_idx:end_idx + 1]
    p1 = p1[start_idx:end_idx + 1]
    p2 = p2[start_idx:end_idx + 1]
    tgt = target_eff[start_idx:end_idx + 1]
    s = float(slippage_bps) / 10000.0  # 滑價比率
    if slippage_arr is not None:
        slip = np.asarray(slippage_arr, dtype=float)[start_idx:end_idx + 1]
    else:
        slip = None
    # 月份的第一個交易日
    months = pd.DatetimeIndex(dates).to_period("M")
    first_of_month = np.concatenate([[True], months[1:] != months[:-1]])

    u1 = 0.0
    u2 = 0.0
    cash = float(initial_capital)
    values = np.zeros(n)
    levs = np.zeros(n)
    total_cost = 0.0      # 手續費＋證交稅
    total_slippage = 0.0  # 滑價成本（與手續費／稅分開統計）
    pending = False  # 明日收盤需再平衡

    def rebalance(tot, w1, w2):
        nonlocal u1, u2, cash, total_cost, total_slippage
        s_i = float(slip[i]) if slip is not None else s  # 當日滑價比率
        notional = 0.0
        v1 = u1 * p1[i]
        v2 = u2 * p2[i]
        d1 = w1 * tot - v1
        d2 = w2 * tot - v2
        # 先賣：以收盤價計的賣出金額 sell_val，實際成交價為收盤×(1−s)；
        # 滑價＝sell_val×s，手續費／稅按實際成交金額計。
        for d, is2 in ((d1, False), (d2, True)):
            if d < 0:
                sell_val = -d
                gross = sell_val * (1 - s_i)
                fee_tax = gross * (COMM + TAX)
                net = gross - fee_tax
                total_slippage += sell_val * s_i
                total_cost += fee_tax
                notional += sell_val
                if is2:
                    u2 -= sell_val / p2[i]
                else:
                    u1 -= sell_val / p1[i]
                cash += net
        # 後買：以收盤價計的買入金額 d，實際成交價為收盤×(1+s)；
        # 現金成本＝d×(1+s)×(1+COMM)，滑價＝d×s。
        for d, is2 in ((d1, False), (d2, True)):
            if d > 0:
                gross = d * (1 + s_i)
                cost = gross * (1 + COMM)
                if cost > cash:
                    d = cash / ((1 + s_i) * (1 + COMM))
                    gross = d * (1 + s_i)
                    cost = cash
                total_slippage += d * s_i
                total_cost += gross * COMM
                notional += d
                if is2:
                    u2 += d / p2[i]
                else:
                    u1 += d / p1[i]
                cash -= cost
        if trade_log is not None:
            trade_log.append({"i": i, "slip": s_i, "notional": notional})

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
    if return_breakdown:
        return values, levs, total_cost, total_slippage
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


def load_all(exec_lag=1):
    """exec_lag: 訊號判定後延遲幾個交易日成交（預設 1，即 T+1 收盤成交；
    設為 2 即 T+2 收盤成交的壓力測試）。"""
    tr_df = pd.read_csv(os.path.join(DATA, "tr_index.csv"), parse_dates=["date"])
    sig = pd.read_csv(os.path.join(DATA, "signal.csv"), parse_dates=["date"])
    assert (tr_df["date"] == sig["date"]).all()
    p1, p2, rc, r_tr = build_price_series(tr_df)
    dates = tr_df["date"].to_numpy()
    # 生效目標：訊號以收盤判定，延遲 exec_lag 個交易日收盤成交 → 目標陣列右移
    tgt_raw = sig["target"].to_numpy(dtype=float)
    if exec_lag <= 0:
        tgt_eff = tgt_raw.copy()
    else:
        tgt_eff = np.concatenate([np.full(exec_lag, tgt_raw[0]), tgt_raw[:-exec_lag]])
    return tr_df, sig, dates, p1, p2, rc, tgt_eff
