# Forex Cloud Agent — XAUUSD research only

Private repository: `kevtnd/AI-Agent`. A rule-based TDI research reporter, not a trained AI prediction model. No broker connection, order placement, or fabricated backtest results.

## Runs

GitHub Actions runs on pushes to main, manual Run workflow, and daily Monday–Friday at 23:30 UTC (06:30 Vietnam, Tuesday–Saturday). This is a daily snapshot, not a realtime M15 alert. GitHub schedules can be delayed and private repositories consume Actions allowance.

Source: free Dukascopy `XAUUSD` BID M1 BI5, price integer / 1000. BID OHLC is used directly; ASK is not needed and midpoint extrema are not invented. M1 timestamps mark minute starts. Current/previous UTC day caches are refreshed on every run to avoid frozen partial days. No fallback to simulated data. Missing dates are reported; provider/network errors fail the job.

## Indicator and sessions

All four frames: **M15, H1, H4, D1**, closed candles only. M15/H1 use UTC interval boundaries. H4 follows New York wall-clock endpoints 01:00, 05:00, 09:00, 13:00, 17:00, 21:00. D1 ends at 17:00 `America/New_York`, with UTC close 21:00 in daylight time and 22:00 in standard time. This defines NY Close; it does not assert exact agreement with an unspecified broker feed.

TDI variant explicitly implemented: Wilder RSI(13) with initial SMA seed; green SMA(2) of RSI; red SMA(7) of RSI; yellow SMA(34) of RSI; volatility bands yellow ± 1.6185 × population standard deviation of RSI(34). Crossovers are candidates, not executable trading recommendations. Exact matching to a particular proprietary TDI requires that indicator's settings and reference values.

Requires at least 50 closed bars per frame. Coverage = observed M1 count / nominal minutes. Thresholds: M15/H1 80%, H4 70% (allows a maintenance hour), D1 90%. Any low-coverage candle in the last 50 bars suppresses the candidate as DATA_QUALITY_HOLD; CSV preserves the diagnostic gaps rather than filling prices. These thresholds do not prove no minute is missing. Missing whole sessions and holidays remain visible in missing_utc_days; there is no complete exchange holiday calendar. Data older than 6 hours on New York weekdays or 96 hours on weekends fails rather than presenting it as current.

## Telegram: enter secrets directly on GitHub

1. Create your bot privately with official Telegram @BotFather. Open the new bot chat and press Start.
2. Obtain your own chat ID privately. If using Telegram getUpdates, its URL contains your bot token: do not share it or screenshots of it.
3. Open https://github.com/kevtnd/AI-Agent/settings/secrets/actions . Choose New repository secret twice:
   - `TELEGRAM_BOT_TOKEN`: bot token.
   - `TELEGRAM_CHAT_ID`: target chat ID.
4. Open Actions → XAUUSD daily research alert → Run workflow → main.
5. Check the run and your Telegram chat. `output/latest.json` records `telegram_status`: sent, not_configured, or failed. A successful data job without secrets does not verify Telegram delivery. One missing secret causes failure. Errors deliberately omit token-bearing request URLs.

Never enter credentials in source files, commits, issue text, logs, or ChatGPT messages. No credentials are required for Dukascopy.

## Validation and artifacts

Python 3.11, dependencies pinned in requirements.txt. Workflow runs pip check and unittest before fetching real data. Synthetic unit fixtures test decoding, Wilder seed, causality, both DST seasons, H4 boundaries, partial candles, stale data, cache refresh, and secret-safe Telegram errors. Unit fixtures are not live prices and are not backtest evidence.

Artifacts (7-day retention): per-frame TDI CSVs and latest.json with UTC generation time, latest provider minute, source, side, indicators, coverage, and Telegram status. Reports can exist even if Telegram delivery failed; inspect the final job conclusion. A provider failure writes error.json with live_report_verified=false; it never fabricates prices. Transient HTTP 429/5xx errors are retried up to five times with bounded exponential waits.

Local commands:

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
python src/cloud_run.py
```

## Operational limitations

First run downloads 120 calendar days and can take several minutes. BI5 endpoint availability and current-day publication latency are outside this project's control. Cold downloads may time out. Current/future provider availability is never inferred from passing unit tests. No profitability, strategy backtest, trained model, or automatic trading is provided. Cache and artifacts remain in the private repository's Actions storage; keep repository visibility Private.
