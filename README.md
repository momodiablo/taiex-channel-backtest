# taiex-channel-backtest

台股「轉折通道」策略回測程式。訊號用加權指數的 ATR 通道判斷大方向，偏多持有 1.5 倍、偏空持有 0.5 倍；1.5 倍 = 50% 0050（或 006208）＋ 50% 00631L（台灣 50 正 2），0.5 倍 = 50% 0050 ＋ 50% 現金。每月第一個交易日投入新資金，順便調回目標倍數。

## 策略規則

全部用對數價格計算，每天收盤後更新一次。

- **ATR**：真實區間 TR = max(最高−最低, |最高−昨收|, |最低−昨收|)，取對數；ATR = 最近 14 天 TR 的平均。
- **確認轉折點（k = 3）**：往上走時記住目前最高的收盤價，收盤從最高點回落超過 3×ATR，確認為「高點」，改往下追蹤；往下走時記住目前最低的收盤價，收盤從最低點反彈超過 3×ATR，確認為「低點」，改往上追蹤。
- **通道**：上緣 = 最近確認的高點；下緣 = 最近確認的低點；S = 上緣和下緣的中點（對數平均）。
- **狀態與倍數**：通道內且 S 最近一次往上重畫 → 1.5 倍；S 最近一次往下重畫 → 0.5 倍；收盤 > 上緣（向上突破）→ 1.5 倍；收盤 < 下緣（向下跌破）→ 0.5 倍。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `fetch_data.py` | 抓取原始資料到 `data/`（見下方資料來源） |
| `signal.py` | 依規則算出每日 ATR、通道、S、目標倍數與切換事件，輸出 `data/signal.csv`、`data/switches.csv` |
| `backtest.py` | 回測主程式：通道策略 vs 定期定額（每月投入 1 萬）；`run_simulation` 支援 `slippage_bps`（預設 5 bps，買進價＝收盤×(1+滑價)、賣出價＝收盤×(1−滑價)，滑價與手續費／稅分開統計）、`slippage_arr`（每日滑價陣列）、`initial_capital`（整筆投入口徑）；`atr_linked_slippage()` 產生 ATR 連動滑價陣列（滑價＝係數×執行前一日 ATR）；`load_all(exec_lag=...)` 設定執行延遲（預設 1，即 T+1 收盤成交） |
| `analyze.py` | 彙整回測統計：年化報酬、期末價值、滾動十年、最大回撤、最差年度，以及滑價對照（0／5／10 bps，輸出 `data/slippage_comparison.json`） |
| `stress_test.py` | 壓力測試：ATR 連動滑價（係數校準至平均約 5／10／20 bps，滑價用執行前一日 ATR）與 T+2 執行，含年度拆解與逐筆切換歸因，輸出 `data/stress_test.json`、`data/stress_test.csv` |
| `walkforward.py` | Walk-forward 驗證：訓練 5 年、測試 2 年、步進 2 年，k ∈ [1.5, 2, 3, 4] × ATR ∈ [10, 14, 20] 共 12 組，訓練段挑參、測試段原封不動驗證，輸出 `data/walkforward.csv`、`data/walkforward_summary.json` |
| `signal_lock.py` | 每天收盤後鎖定當日訊號到 `data/signal_locks.csv`（冪等、新鮮度檢查、回填標示），並對已鎖定滿 20 個交易日的紀錄做診斷性評分 |
| `track_check.py` | 比對合成部位與實際 0050／00631L 股價的追蹤誤差，輸出 `data/tracking_check.json` |
| `REPORT.md` | 獨立驗證報告：逐項核對、方法、風險；第 8 節為 2026-12-13 的滑價、walk-forward、訊號鎖定更新；第 9 節為同日的 ATR 連動滑價與 T+2 執行壓力測試 |

## 使用方式

```bash
pip install numpy pandas requests
python3 fetch_data.py   # 抓資料（約 2005-01 至最新收盤）
python3 signal.py       # 算訊號，印出最近切換與指定日期狀態
python3 backtest.py     # 跑回測
python3 analyze.py      # 印統計結果（含滑價對照）
python3 walkforward.py  # walk-forward 驗證（約 2 秒）
python3 signal_lock.py  # 鎖定最近一個已完成交易日的訊號
python3 signal_lock.py --backfill  # 回填全部歷史鎖定（來源標為 backfill）
python3 stress_test.py  # ATR 連動滑價與 T+2 執行壓力測試（約 2 秒）
```

注意：各程式以自己所在目錄為準找 `data/`，clone 到任何位置都能直接跑，不用改路徑。

滑價說明：`run_simulation` 的 `slippage_bps` 預設為 5（0.05%）。設為 0 時結果與舊版一致。`analyze.py` 會同時跑 0／5／10 bps 對照，見 `data/slippage_comparison.json` 與 REPORT.md 第 8 節。

壓力測試說明：`stress_test.py` 另測 ATR 連動滑價與 T+2 執行，見 REPORT.md 第 9 節。ATR 連動用 `backtest.atr_linked_slippage()`，滑價＝係數×執行前一日 ATR（絕不用執行日當天 ATR）；執行延遲用 `load_all(exec_lag=2)`，訊號判定不變，只有生效目標右移。先行版本 `stress_tests.py`／`STRESS_TESTS.md` 用的是執行日當天 ATR，方法有誤，數字僅供參考，不採為結論。

## 資料來源與限制

- 加權指數每日 OHLC：Yahoo Finance `^TWII`（證交所公開 JSON 介面不提供大盤 OHLC，故以 Yahoo 的 OHLC 為替代；收盤價會再與證交所 FMTQIK 交叉驗證）。
- 含股利的報酬指數：證交所 MI_INDEX「發行量加權股價報酬指數」，2009-01-02 起。2005–2008 年報酬指數以價格指數日報酬 × 每年固定股利加成還原，並以年底報酬指數值校準。
- 00631L 於 2014 年才上市，2014 年以前的槓桿部位為合成模擬（日報酬 = 2×報酬指數日報酬 − 現金利率 − 1.16% 費用），非實際可交易價格。
- 成本假設：手續費 0.1425%，ETF 賣出另加證交稅 0.1%，1 倍 ETF 管理費每年 0.2%，現金年息 1%，滑價預設 5 bps（買進價＝收盤×(1+滑價)、賣出價＝收盤×(1−滑價)）。
- 訊號只用前一天收盤以前的資料，下一個交易日收盤成交。

## 免責聲明

本程式僅供回測驗證與研究使用，不構成投資建議。回測結果不代表未來表現。
