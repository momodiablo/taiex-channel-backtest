"""轉折通道訊號實作（依筆記第 2 節，全部用對數價格）。

規則重述：
- TR_t = max(lnH-lnL, |lnH-lnC_{t-1}|, |lnL-lnC_{t-1}|)
- ATR_t = 最近 14 天 TR 的平均（含當天）
- 往上追蹤時記最高收盤價；收盤從最高點回落超過 3×ATR → 確認「高點」，
  改往下追蹤；往下追蹤時記最低收盤價；收盤從最低點反彈超過 3×ATR →
  確認「低點」，改往上追蹤。
- 上緣 = 最近確認的高點；下緣 = 最近確認的低點；
  S = exp((ln上緣 + ln下緣)/2)（對數平均＝幾何平均）。
- 位置（以當日收盤判定，供下一個交易日執行）：
  收盤 > 上緣 → 向上突破，1.5 倍；收盤 < 下緣 → 向下跌破，0.5 倍；
  通道內：S 最近一次往上重畫 → 1.5 倍；S 最近一次往下重畫 → 0.5 倍。
- 初始方向：第一天往上追蹤（敏感度測試：改往下亦同，見 REPORT）。

輸出 data/signal.csv：每日 ATR、追蹤方向、上下緣、S、S 變動方向、
狀態、目標倍數，以及切換事件表。
"""
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")


def compute_signal(k=3.0, atr_n=14, initial_direction="up", write=True):
    """write=False 時只回傳結果、不寫 data/signal.csv 與 data/switches.csv
    （供 walkforward.py 快取各參數組合的訊號，避免覆寫預設 k=3 的檔案）。"""
    df = pd.read_csv(os.path.join(DATA, "twii_ohlc.csv"), parse_dates=["date"])
    df = df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    n = len(df)

    lc = np.log(close)
    lh = np.log(high)
    ll = np.log(low)

    # TR（對數）
    tr = np.full(n, np.nan)
    tr[0] = lh[0] - ll[0]
    prev_close_log = np.concatenate([[lc[0]], lc[:-1]])
    tr[1:] = np.maximum.reduce([
        lh[1:] - ll[1:],
        np.abs(lh[1:] - prev_close_log[1:]),
        np.abs(ll[1:] - prev_close_log[1:]),
    ])
    atr = pd.Series(tr).rolling(atr_n).mean().to_numpy()

    direction = np.full(n, "", dtype=object)      # 'up' / 'down' 追蹤方向
    extreme = np.full(n, np.nan)                  # 追蹤中的極值（收盤價）
    upper = np.full(n, np.nan)                    # 最近確認的高點
    lower = np.full(n, np.nan)                    # 最近確認的低點
    s_val = np.full(n, np.nan)
    s_move = np.full(n, "", dtype=object)         # 最近一次 S 變動：'up'/'down'
    state = np.full(n, "", dtype=object)          # 'in'/'breakout'/'breakdown'
    target = np.full(n, np.nan)                   # 當日收盤判定的目標倍數

    dir_now = initial_direction
    ext_now = close[0]
    up_now = np.nan
    lo_now = np.nan
    s_now = np.nan
    s_last_move = ""  # 'up' / 'down'
    state_now = "in"  # 黏性狀態：breakout/breakdown 只在下一個轉折確認後才回到 in

    for i in range(n):
        confirmed = ""  # 'high' / 'low' / ''
        if i >= atr_n - 1 and not np.isnan(atr[i]):
            c = close[i]
            a = atr[i]
            if dir_now == "up":
                if c > ext_now:
                    ext_now = c
                if np.log(c) < np.log(ext_now) - k * a:
                    # 確認高點
                    new_up = ext_now
                    if not np.isnan(lo_now):
                        new_s = float(np.exp((np.log(new_up) + np.log(lo_now)) / 2))
                        if not np.isnan(s_now):
                            s_last_move = "up" if new_s > s_now else "down"
                        s_now = new_s
                    up_now = new_up
                    dir_now = "down"
                    ext_now = c
                    confirmed = "high"
            else:  # down
                if c < ext_now:
                    ext_now = c
                if np.log(c) > np.log(ext_now) + k * a:
                    # 確認低點
                    new_lo = ext_now
                    if not np.isnan(up_now):
                        new_s = float(np.exp((np.log(up_now) + np.log(new_lo)) / 2))
                        if not np.isnan(s_now):
                            s_last_move = "up" if new_s > s_now else "down"
                        s_now = new_s
                    lo_now = new_lo
                    dir_now = "up"
                    ext_now = c
                    confirmed = "low"

        direction[i] = dir_now
        extreme[i] = ext_now
        upper[i] = up_now
        lower[i] = lo_now
        s_val[i] = s_now
        s_move[i] = s_last_move

        # 黏性狀態轉移（依筆記第 2 節狀態表）
        c = close[i]
        if state_now == "breakout":
            if confirmed == "high":
                state_now = "in"
        elif state_now == "breakdown":
            if confirmed == "low":
                state_now = "in"
        else:  # in
            if not np.isnan(up_now) and c > up_now:
                state_now = "breakout"
            elif not np.isnan(lo_now) and c < lo_now:
                state_now = "breakdown"
        state[i] = state_now
        if state_now == "breakout":
            target[i] = 1.5
        elif state_now == "breakdown":
            target[i] = 0.5
        elif not np.isnan(s_now):
            target[i] = 1.5 if s_last_move == "up" else 0.5
        else:
            target[i] = np.nan

    out = df[["date"]].copy()
    out["close"] = close
    out["atr"] = atr
    out["direction"] = direction
    out["track_extreme"] = extreme
    out["upper"] = upper
    out["lower"] = lower
    out["S"] = s_val
    out["s_move"] = s_move
    out["state"] = state
    out["target"] = target
    if write:
        out.to_csv(os.path.join(DATA, "signal.csv"), index=False)

        # 切換事件（目標倍數變動的收盤日）
        sw = out.dropna(subset=["target"]).copy()
        sw["prev_target"] = sw["target"].shift(1)
        events = sw[sw["target"] != sw["prev_target"]][
            ["date", "close", "target", "state", "upper", "lower", "S"]
        ]
        events.to_csv(os.path.join(DATA, "switches.csv"), index=False)
        return out, events
    # 不寫檔時仍回傳同格式的切換事件（不落盤）
    sw = out.dropna(subset=["target"]).copy()
    sw["prev_target"] = sw["target"].shift(1)
    events = sw[sw["target"] != sw["prev_target"]][
        ["date", "close", "target", "state", "upper", "lower", "S"]
    ]
    return out, events


if __name__ == "__main__":
    sig, ev = compute_signal()
    print("signal rows:", len(sig))
    print("switches:", len(ev))
    print(ev.tail(30).to_string(index=False))
    # 2026-12-11 狀態
    row = sig[sig["date"] == "2026-12-11"]
    print("\n2026-12-11:")
    print(row.to_string(index=False))
    # 最近 5 次切換
    print("\n最近 5 次切換：")
    print(ev.tail(5).to_string(index=False))
