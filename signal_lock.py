"""訊號鎖定與評分（signal_lock.py）。

用途：每天收盤後把當日轉折通道訊號鎖定下來，寫入
data/signal_locks.csv，事後可以對帳、評分。借鑑家豪
global-market-lab 的「鎖定預測＋事後評分」做法，但只做鎖定與
診斷，不拿它當策略成敗的判決。

鎖定欄位：日期、收盤價、ATR、upper／lower／S、s_move、state、
target、追蹤方向與追蹤極值、觸發價（確認高點／確認低點）、
S 若確認重畫後的值、來源（live／backfill）、鎖定時間。

規則：
- 只鎖定已有收盤價的已完成交易日；未來日期、或資料裡沒有的
  日期，一律拒絕（新鮮度檢查）。
- 同一日期重複執行冪等：已鎖定的日期不再重複寫入。
- 回填（--backfill）會把歷史日期全部鎖定，但來源標為 backfill，
  明確不是當時即時鎖定。
- 預設不加參數時，只鎖定最近一個已完成交易日；若該日不是今天，
  來源標為 backfill（誠實標示）。
- 評分（診斷性質，非判決）：對已鎖定超過 20 個交易日的紀錄，
  看之後 20 個交易日的加權指數報酬。1.5 倍預期上漲、0.5 倍預期
  下跌，算命中率。但 0.5 倍仍是做多半倉，不是看空；這個命中率
  只是診斷，不能當作策略成敗的判決。鎖定的主要目的是可稽核、
  事後對帳，不是預測次日漲跌。

用法：
    python3 signal_lock.py                 # 鎖定最近一個已完成交易日
    python3 signal_lock.py --date 2026-12-11
    python3 signal_lock.py --backfill      # 回填全部歷史鎖定（來源=backfill）
    python3 signal_lock.py --score-only   # 只重算評分，不新增鎖定
"""
import argparse
import math
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
LOCKS = os.path.join(DATA, "signal_locks.csv")
GRADE_HORIZON = 20  # 評分窗口：之後 20 個交易日

COLUMNS = [
    "date", "close", "atr", "upper", "lower", "S", "s_move", "state",
    "target", "direction", "track_extreme",
    "trigger_confirm_high", "trigger_confirm_low", "trigger_price",
    "S_redrawn_if_confirmed", "source", "locked_at",
    "ret20", "hit_diagnostic", "graded",
]


def load_signal():
    sig = pd.read_csv(os.path.join(DATA, "signal.csv"), parse_dates=["date"])
    sig = sig.sort_values("date").reset_index(drop=True)
    return sig


def load_locks():
    if os.path.exists(LOCKS):
        df = pd.read_csv(LOCKS, parse_dates=["date"])
        return df
    return pd.DataFrame(columns=COLUMNS)


def trigger_prices(row):
    """觸發價：追蹤方向往上時，收盤從最高點回落超過 3×ATR 確認高點；
    往下時，收盤從最低點反彈超過 3×ATR 確認低點。ATR 為對數報酬，
    價格觸發價以 exp 換算。S 若確認重畫，為上下緣的幾何平均。"""
    atr = float(row["atr"])
    ext = float(row["track_extreme"])
    upper = float(row["upper"]) if pd.notna(row["upper"]) else np.nan
    lower = float(row["lower"]) if pd.notna(row["lower"]) else np.nan
    trig_high = ext * math.exp(-3 * atr)   # 確認高點：收盤跌破此價
    trig_low = ext * math.exp(3 * atr)     # 確認低點：收盤漲破此價
    if row["direction"] == "down":
        trig = trig_low
        s_new = math.sqrt(upper * ext) if not np.isnan(upper) else np.nan
    else:
        trig = trig_high
        s_new = math.sqrt(ext * lower) if not np.isnan(lower) else np.nan
    return trig_high, trig_low, trig, s_new


def lock_row(sig, date, source, now_str):
    """鎖定單一日訊號。date 必須是 signal.csv 裡已有的已完成交易日，
    否則拒絕（新鮮度檢查）。回傳該日的鎖定紀錄 dict。"""
    row = sig[sig["date"] == pd.Timestamp(date)]
    if row.empty:
        raise ValueError(f"拒絕鎖定：{date} 不是已完成交易日（無收盤價）")
    r = row.iloc[0]
    if pd.isna(r["target"]):
        raise ValueError(f"拒絕鎖定：{date} 通道尚未建立、無目標倍數")
    trig_high, trig_low, trig, s_new = trigger_prices(r)
    return {
        "date": pd.Timestamp(date),
        "close": float(r["close"]),
        "atr": float(r["atr"]),
        "upper": float(r["upper"]),
        "lower": float(r["lower"]),
        "S": float(r["S"]),
        "s_move": r["s_move"],
        "state": r["state"],
        "target": float(r["target"]),
        "direction": r["direction"],
        "track_extreme": float(r["track_extreme"]),
        "trigger_confirm_high": trig_high,
        "trigger_confirm_low": trig_low,
        "trigger_price": trig,
        "S_redrawn_if_confirmed": s_new,
        "source": source,
        "locked_at": now_str,
        "ret20": np.nan,
        "hit_diagnostic": "",
        "graded": False,
    }


def append_lock(locks, rec):
    """把一筆鎖定紀錄接上 locks（空表時直接建表，避免 concat 警告）。"""
    new = pd.DataFrame([rec])
    if len(locks) == 0:
        return new
    return pd.concat([locks, new], ignore_index=True)


def score_locks(locks, sig):
    """對已鎖定超過 20 個交易日的紀錄評分：之後 20 個交易日的
    加權指數報酬。命中定義（僅診斷）：target 1.5 且報酬 >0，或
    target 0.5 且報酬 <0。0.5 倍仍是做多半倉，不是看空，此命中率
    不能當作策略成敗的判決。"""
    sig = sig.reset_index(drop=True)
    pos = {d: i for i, d in enumerate(sig["date"])}
    closes = sig["close"].to_numpy(dtype=float)
    for idx, row in locks.iterrows():
        if row["graded"]:
            continue
        i = pos.get(pd.Timestamp(row["date"]))
        if i is None or i + GRADE_HORIZON >= len(sig):
            continue
        ret20 = closes[i + GRADE_HORIZON] / closes[i] - 1.0
        target = float(row["target"])
        hit = (target == 1.5 and ret20 > 0) or (target == 0.5 and ret20 < 0)
        locks.at[idx, "ret20"] = ret20
        locks.at[idx, "hit_diagnostic"] = "hit" if hit else "miss"
        locks.at[idx, "graded"] = True
    return locks


def save_locks(locks):
    locks = locks.sort_values("date").reset_index(drop=True)
    for c in COLUMNS:
        if c not in locks.columns:
            locks[c] = np.nan if c in ("ret20",) else ""
    locks = locks[COLUMNS]
    locks.to_csv(LOCKS, index=False, date_format="%Y-%m-%d")
    return locks


def main():
    ap = argparse.ArgumentParser(description="鎖定當日轉折通道訊號")
    ap.add_argument("--date", default=None, help="指定鎖定日期（YYYY-MM-DD）")
    ap.add_argument("--backfill", action="store_true",
                    help="回填全部歷史鎖定（來源標為 backfill）")
    ap.add_argument("--score-only", action="store_true",
                    help="只重算評分，不新增鎖定")
    args = ap.parse_args()

    sig = load_signal()
    last_date = sig["date"].max()
    today = pd.Timestamp(datetime.now().strftime("%Y-%m-%d"))
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    locks = load_locks()
    locked_dates = set(pd.to_datetime(locks["date"]).dt.date) if len(locks) else set()

    added = 0
    if not args.score_only:
        if args.backfill:
            dates = sig[sig["target"].notna()]["date"]
            for d in dates:
                if d.date() in locked_dates:
                    continue
                try:
                    rec = lock_row(sig, d, "backfill", now_str)
                except ValueError as e:
                    print("跳過：", e)
                    continue
                locks = append_lock(locks, rec)
                locked_dates.add(d.date())
                added += 1
            print(f"回填新增 {added} 筆（來源=backfill，非當時即時鎖定）")
        else:
            target_date = pd.Timestamp(args.date) if args.date else last_date
            # 新鮮度檢查：未來日期、或無收盤價的日期，一律拒絕
            if target_date > last_date:
                print(f"拒絕鎖定：{target_date.date()} 尚未收盤／無收盤價，"
                      f"最近已完成交易日為 {last_date.date()}")
                return 1
            if target_date.date() in locked_dates:
                print(f"已鎖定過 {target_date.date()}，冪等跳過（不重複寫入）")
            else:
                source = "live" if target_date.date() == today.date() else "backfill"
                rec = lock_row(sig, target_date, source, now_str)
                locks = append_lock(locks, rec)
                added += 1
                print(f"鎖定 {target_date.date()}：收盤 {rec['close']:,.2f}，"
                      f"目標 {rec['target']} 倍，狀態 {rec['state']}，"
                      f"來源={source}")

    locks = score_locks(locks, sig)
    locks = save_locks(locks)
    graded = locks[locks["graded"] == True]  # noqa: E712
    n_graded = len(graded)
    print(f"鎖定總筆數：{len(locks)}（已評分 {n_graded} 筆，"
          f"來源 live {int((locks['source'] == 'live').sum())} 筆、"
          f"backfill {int((locks['source'] == 'backfill').sum())} 筆）")
    if n_graded:
        hits = int((graded["hit_diagnostic"] == "hit").sum())
        print(f"診斷性評分（之後 20 個交易日）：命中 {hits}/{n_graded} "
              f"= {hits / n_graded * 100:.1f}%")
        for t in (1.5, 0.5):
            sub = graded[graded["target"] == t]
            if len(sub):
                h = int((sub["hit_diagnostic"] == "hit").sum())
                print(f"  目標 {t} 倍：{len(sub)} 筆，命中 {h} 筆"
                      f"（{h / len(sub) * 100:.1f}%），"
                      f"之後 20 日平均報酬 {sub['ret20'].mean() * 100:+.2f}%")
        print("注意：0.5 倍仍是做多半倉、不是看空，此命中率只是診斷，"
              "不能當作策略成敗的判決；鎖定的主要目的是可稽核、事後對帳。")
    else:
        print("尚無可評分的鎖定（需鎖定滿 20 個交易日後才有之後 20 日報酬）。")
    print(f"最近一筆鎖定：{locks.iloc[-1]['date'].date()}，"
          f"目標 {locks.iloc[-1]['target']} 倍")
    return 0


if __name__ == "__main__":
    sys.exit(main())
