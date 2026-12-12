"""抓取驗證用原始資料。

資料來源：
1. Yahoo Finance ^TWII（發行量加權股價指數）每日 OHLC，2005-01-03 至 2026-12-11。
   用途：訊號的 ATR / 轉折點計算（證交所公開 JSON 介面不提供大盤 OHLC，
   故以 Yahoo 的 OHLC 為替代；收盤價會再與證交所 FMTQIK 交叉驗證）。
2. 證交所 MI_INDEX（type=IND）每日「發行量加權股價報酬指數」收盤價，
   2009-01-02 至 2026-12-11（該端點 2009 年以前無資料）。
   用途：含股利的報酬序列（1 倍 ETF 與正 2 的報酬基礎）。
3. 2005-2008 年報酬指數：證交所線上資料不足，以價格指數日報酬 ×
   每年固定股利加成還原，並以年底報酬指數值（2004: 6,478.80；2005: 7,187.69；
   2006: 8,944.43；2007: 10,062.16；2008: 5,728.51）校準，
   來源為 0050 歷年報酬整理（feichih.pixnet.net，數據與證交所一致，
   2009-2013 年底值已與 MI_INDEX 逐一核對相符）。
"""
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(BASE, exist_ok=True)

# ---------------------------------------------------------------- Yahoo ^TWII
def fetch_twii():
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/%5ETWII"
           "?period1=1104537600&period2=1797000000&interval=1d")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    res = r.json()["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    import datetime
    rows = []
    for t, o, h, l, c in zip(ts, q["open"], q["high"], q["low"], q["close"]):
        d = datetime.datetime.fromtimestamp(t, datetime.timezone.utc).date()
        rows.append((d.isoformat(), o, h, l, c))
    out = os.path.join(BASE, "twii_ohlc.csv")
    with open(out, "w") as f:
        f.write("date,open,high,low,close\n")
        for d, o, h, l, c in rows:
            f.write(f"{d},{o},{h},{l},{c}\n")
    print("twii rows:", len(rows), "first:", rows[0][0], "last:", rows[-1][0])
    return rows

# ------------------------------------------------- TWSE MI_INDEX 報酬指數
def fetch_tr_one(date_str):
    """date_str: YYYYMMDD。回傳報酬指數收盤價（float）或 None。"""
    url = (f"https://www.twse.com.tw/exchangeReport/MI_INDEX"
           f"?response=json&date={date_str}&type=IND")
    last_err = None
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=30)
            d = r.json()
            for t in d.get("tables", []):
                if t.get("title") and "報酬指數" in t["title"] and "臺灣證券交易所" in t["title"]:
                    for row in t["data"]:
                        if row[0] == "發行量加權股價報酬指數":
                            return float(row[1].replace(",", ""))
            return None  # 當日無交易或無該表
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1.0 + attempt * 2 + random.random())
    print("FAILED", date_str, last_err)
    return "FAILED"


def fetch_tr_all(trading_days):
    """trading_days: list of 'YYYY-MM-DD'。平行抓取，逐筆寫入 jsonl checkpoint。"""
    ckpt = os.path.join(BASE, "tr_index_raw.jsonl")
    done = {}
    if os.path.exists(ckpt):
        with open(ckpt) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done[rec["date"]] = rec["tr_close"]
                except json.JSONDecodeError:
                    pass
    todo = [d for d in trading_days if d not in done]
    print(f"TR fetch: total {len(trading_days)}, already done {len(done)}, todo {len(todo)}")
    with open(ckpt, "a") as f:
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(fetch_tr_one, d.replace("-", "")): d for d in todo}
            n = 0
            for fut in as_completed(futs):
                d = futs[fut]
                v = fut.result()
                f.write(json.dumps({"date": d, "tr_close": v}, ensure_ascii=False) + "\n")
                f.flush()
                n += 1
                if n % 200 == 0:
                    print(f"  ...{n}/{len(todo)}")
    # 彙整成 CSV
    recs = {}
    with open(ckpt) as f:
        for line in f:
            try:
                rec = json.loads(line)
                recs[rec["date"]] = rec["tr_close"]
            except json.JSONDecodeError:
                pass
    out = os.path.join(BASE, "tr_index_raw.csv")
    with open(out, "w") as f:
        f.write("date,tr_close\n")
        for d in sorted(recs):
            f.write(f"{d},{recs[d]}\n")
    fails = [d for d, v in recs.items() if v == "FAILED"]
    nones = [d for d, v in recs.items() if v is None]
    print("TR done. rows:", len(recs), "FAILED:", len(fails), "None:", len(nones))
    if fails:
        print("failed dates:", fails[:20])
    return recs


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "twii"):
        rows = fetch_twii()
    if mode in ("all", "tr"):
        # 交易日清單來自 Yahoo OHLC（2009-01-02 起）
        import pandas as pd
        twii = pd.read_csv(os.path.join(BASE, "twii_ohlc.csv"), parse_dates=["date"])
        days = sorted(twii.loc[twii["date"] >= "2009-01-02", "date"].dt.strftime("%Y-%m-%d"))
        fetch_tr_all(days)
