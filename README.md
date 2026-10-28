# Forex Agent — XAU/USD spot TDI research

Private repository `kevtnd/AI-Agent`. Rule-based indicators; no trained prediction model, broker order API, order placement or fabricated backtest results.

## Active data source: Gold-API

Dukascopy's original public BI5 download returns HTTP 429 with a link to a new S3 Requester Pays workflow. The active collector now uses the documented Gold-API `/ohlc/XAU` endpoint, authenticated through `GOLD_API_KEY`. The original Dukascopy modules remain for offline research, not the production schedule.

Real GitHub run https://github.com/kevtnd/AI-Agent/actions/runs/40717127524 verified valid provider OHLC and matching requested timestamps for M15, H1, H4, D1, and a D1 segment 90 days earlier. It did NOT validate a full TDI history. Its Telegram step failed. `data/gold_api_seed.json` contains the four verified recent candles and the five-call quota reservation from that run, never example prices or credentials.

Gold-API describes its data as XAU/USD spot, USD per troy ounce. Price basis is provider spot, not a claim of BID/ASK quotes or equality with any broker. API contract: https://gold-api.com/llms.txt . Free OHLC/history allowance: 10 shared calls/hour. Each candle requires one request. No key rotation, multiple-account quota circumvention, proxy bypass or simulated fallback.

## Automated collection and warmup

Workflow: **Gold-API collector and daily TDI report**.

- Hourly collection at minute 17 UTC, at most 8 OHLC calls per rolling hour, leaving two calls of headroom. Schedules may be delayed.
- Daily report-only run Monday–Friday 23:37 UTC, i.e. 06:37 Vietnam Tuesday–Saturday. This run spends no OHLC quota.
- Initial collection targets 60 closed bars/frame. The latest 50 expected trading bars must all exist before a frame is ready. No price filling or silent gap bridging.
- Until enough history exists, output says `warming_up`, with collected/target counts and `tdi_verified=false`. A green collection job means that collection ran correctly, NOT that all TDI frames are ready.
- Free-quota warmup can take several days, depending on scheduled run delays, market hours, API failures and new candles arriving. No exact completion time is promised.
- Telegram sends the first fully ready report, then daily reports. It does not spam hourly warmup updates. Deployment sends one clearly labeled connection test.
- No M5 collection is enabled. M5 alone needs 12 candles/hour, more than the free 10/hour allowance; use a provider-approved plan if higher frequency is needed.

## Time alignment and indicator

M15/H1: UTC interval boundaries. H4: New York wall-clock endpoints 01,05,09,13,17,21. D1: 17:00 America/New_York, automatically following DST. Requests use inclusive start and end one second before the next boundary. Returned timestamps and OHLC ordering are validated.

Expected spot-metal sessions: Sunday 18:00 to Friday 17:00 NY, with weekday 17:00–18:00 maintenance. This is an explicit session assumption, not a complete holiday calendar. Holiday or empty API responses are reported as errors and retried in a later run; prices are never invented. Matching a particular broker requires a separate reference-feed comparison.

TDI variant: Wilder RSI(13), initial SMA seed; green SMA(2), red SMA(7), yellow SMA(34) of RSI; bands yellow ± 1.6185 × population RSI standard deviation(34). Crossovers are research candidates. A 50–60-bar RSI warmup is finite and can differ from a chart initialized with a longer history.

## Private durable state

Workflow uses repository-scoped `contents: write` only to create/update `data/gold_api_state.json` on the **gold-data** branch. This stores real candles, quota timestamps and last report date, not secrets. State is committed BEFORE reserving network work, so a killed job conservatively consumes its quota allocation. Writes use the current file SHA and jobs share a concurrency group. Main remains the code branch. Retain Private visibility.

Artifacts retained 7 days: `latest.json`, per-frame CSVs when ready, or `error.json`. Inspect `status`, `tdi_verified`, `errors` and `telegram_status`, not only the green/red badge.

## Secrets and Telegram

At https://github.com/kevtnd/AI-Agent/settings/secrets/actions create:

- `GOLD_API_KEY`: your private Gold-API key.
- `TELEGRAM_BOT_TOKEN`: current bot token, without `bot`, URL or spaces.
- `TELEGRAM_CHAT_ID`: target chat ID. Open the bot chat and press Start.

Do not paste credentials into chat, code, commits or screenshots. Revoke any previously disclosed token before using its replacement. Telegram diagnostics print HTTP status and fixed safe hints only; never token-bearing URLs or raw provider error bodies.

Manual **Telegram connection check** is independent of market data and uses no Gold-API quota.

## Validation

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
```

Offline tests use explicitly synthetic fixtures for session boundaries, DST, causal RSI/TDI, missing history, OHLC decoding, quota planning, stale data and safe credential handling. These tests are not live price evidence. Python 3.11 is used by Actions.

No profitability, trade execution, broker matching or complete live TDI result is claimed until the corresponding real output is verified.
