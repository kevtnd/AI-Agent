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

## One-year historical feed, seasonal features and actual model training

A separate workflow **One-year real history and seasonal H1 training** downloads HistData XAUUSD BID M1 monthly archives through their public download form, with one-second spacing. It runs on relevant code deployment, manual dispatch, and Sundays 03:43 UTC (10:43 Vietnam). No extra Gold-API requests, accounts, keys or payments are used for this bootstrap.

The research window is one calendar year ending at the latest complete New York daily session found in the actual downloaded data. It does not assume the archive includes today. The first local run used **2025-10-23 21:00 UTC through 2026-10-23 21:00 UTC**. This is historical research, not live performance.

HistData states that its timestamps are **fixed EST UTC-5 without DST**. The loader converts those to UTC first, then aggregates M15/H1/H4/D1 using New York Close. Confusing fixed EST with America/New_York would shift summer candles by one hour.

### Data quality and source identity

- HistData BID data stays on the private **histdata-research** branch; it is never merged into the Gold-API live series. A model trained on HistData has not been validated for the Gold-API domain.
- Raw ZIP SHA256, first/last timestamps, duplicate counts, quarantined timestamps, missing expected bars, and M1 coverage are in `history_manifest.json`.
- Exactly identical duplicate records are deduplicated. ALL versions of conflicting M1 timestamps are quarantined, never averaged or selected for better results. No prices are filled.
- Aggregates below the existing M1 coverage thresholds are removed. Expected-session coverage is disclosed separately; the session calendar is not a complete holiday calendar.
- Research training requires at least 90% observed expected bars for each H1/H4/D1 input and at least 600 labeled feature rows after indicator warmup. This is a heuristic acceptance gate for an experimental model, not a certification of complete data. `complete` stays false when there are missing expected bars; `accepted_for_research` is a separate field.
- The first local dataset retained M15 22,849 / 24,012 expected; H1 5,720 / 6,003; H4 1,498 / 1,566; D1 242 / 261. The manifest lists every missing expected endpoint.

### Model and evaluation recipe

Initial model: fixed-C logistic regression predicting whether the **next expected trading H1 close is greater than the current H1 close**. It uses H1 returns/ranges/volatility plus causal TDI features from H1/H4/D1. M15 history is exported but is not the prediction timeframe of this first model. No M5 entry model is claimed.

Calendar features: New York hour, weekday and month as sine/cosine pairs; calendar month-end; New York DST flag. Higher-frame features are merged backward by candle END timestamp, with observed-age features and maximum age limits. No future H4/D1 bar is used. Labels across missing expected H1 bars are discarded.

Evaluation is chronological 60% train / 20% validation / 20% final test. Labels touching the next split are purged. Scaling is fit on train only. Three expanding-window folds within training are reported separately. Model settings and 0.5 threshold are fixed; the test is not used to tune or choose the model. Reports compare:

1. Model with calendar features.
2. Fixed training-class-frequency baseline.
3. Same model recipe without calendar features (an ablation, not test-based selection).

Reported metrics: accuracy, balanced accuracy, ROC AUC, log-loss, sample counts, split dates, fold results, and test results by calendar month. One annual cycle does NOT establish recurring annual seasonality. Multiple years and independent subsequent data are needed for that claim.

The first LOCAL real-data run achieved final-test accuracy 51.77%, balanced accuracy 53.02%, AUC 0.5439 on 877 samples. Test log-loss 0.6993 was WORSE than the constant training-frequency baseline 0.6946. Validation AUC was 0.4932. This is weak/mixed evidence, not a profitable strategy or a deployment recommendation. The workflow must independently verify the actual run before GitHub results are claimed.

### Outputs and operation

Historical prices are stored in immutable SHA-referenced chunks of at most 400 candles, with a committed snapshot manifest. This removes the old 300-bar retention limit and avoids GitHub's large contents-response limit. Legacy Gold-API state migrates without losing its quota ledger. Model parameters and quality reports persist on histdata-research; workflow artifacts contain cleaned CSVs, training dataset, metrics/model JSON, manifest, and raw ZIPs (30-day retention).

The model is **research-only**: `production_inference_enabled=false`, `auto_trading=false`. No spread/slippage/commission/position sizing or trade execution is modeled. Directional classification metrics are NOT PnL, drawdown or live trading results. No assumption of transaction-cost-adjusted profitability is made.

The optional slow API-only one-year backfill remains disabled by default (`COLLECT_YEAR_VIA_GOLD_API=false`) because roughly 31,800 OHLC requests would take at least 166 days even if all eight calls/hour were allocated to history. HistData is used to bootstrap research instead; live Gold-API collection continues separately.

## Asia, Europe/Frankfurt, London and New York sessions

Session definitions are explicit OTC **research conventions**, not official exchange opening hours or a broker/holiday calendar. Endpoints are start-inclusive and end-exclusive, weekdays in each location:

| Session | Local hours | Timezone |
|---|---|---|
| Asia / Tokyo proxy | 09:00–18:00 | Asia/Tokyo |
| Europe / Frankfurt proxy | 08:00–17:00 | Europe/Berlin |
| London | 08:00–17:00 | Europe/London |
| New York | 08:00–17:00 | America/New_York |

Europe-wide is the union of Frankfurt and London, not a fifth independent market. Each session has active/first-hour/last-hour flags and elapsed fraction. Additional interactions mark Asia–London, Frankfurt–London and London–New York overlaps. Local timezone conversion automatically handles British, European and US DST, including mismatch weeks. Tokyo has no DST.

Training features are keyed to the decision timestamp (completed H1 END / next H1 start). They contain time information already known at that instant, not future session prices. The live collector reports session flags at report time separately from flags at each latest ready candle's close.

Reports include per-session historical test metrics and sample counts, with a small-sample warning below 100 rows. Independent session groups overlap and MUST NOT be added together. The separate `heldout_by_disjoint_session_regime` table assigns each row to exactly one combination and its counts sum to the test population. A large Europe aggregate is not an extra independent confirmation of London/Frankfurt results.

Fixed comparisons include the full model, a model without calendar features (sessions also excluded), a model without session features (other calendar features retained), and the training-frequency baseline. The historical holdout was already reported in the previous model version: these additional session results are exploratory, not a new untouched test. Fresh future data or a separately reserved evaluation period is required before treating an apparent improvement as confirmed. No best-session filter is selected from test results, and no session-specific trade execution is enabled.

## Narrow-stop M5/M15/M30 model comparison — exploratory simulation

The separate manual/deployment workflow **M5 M15 M30 TP-SL model comparison (simulation)** compares logistic regression, LightGBM and CatBoost. This changes the supervised target from next-H1 direction to whether a nominal TP is reached before SL within 60 observed M1 minutes. It does NOT establish a universally best model, broker fill quality, or a live-ready sniping strategy.

Prespecified research grid: M5/M15/M30; stop distances 0.25 or 0.50 of the prior completed entry-frame ATR(14); nominal TP multiples 3R, 5R, 8R. These are experimental ATR-based stop scenarios, NOT the user's measured stop rules. Both long and short candidates are generated, and a calibrated probability filter can take neither. No claim is made that each bar is the user's actual setup.

Features: causal TDI, returns, range/body/volatility, lagged swing-level distances, session/overlap flags and backward-joined closed H1/H4 context. The full entry candle must have every observed minute. Each execution window must contain all 60 consecutive real M1 timestamps. This deliberately excludes missing windows and may bias the sample toward better-covered periods; excluded prices are never filled.

Execution is a **BID-only approximation**: entry at next observed M1 open; stop gap fills at the worse minute open; simultaneous TP and SL within one minute are conservatively assigned a stop loss. Intraminute order and actual ASK are unknown. Cost scenarios subtract 0.20 / 0.50 / 1.00 USD per troy ounce of round-trip PRICE movement. They are NOT observed spreads, actual fees, account-dollar losses or a substitute for broker bid/ask tick data. No position sizing/compounding is modeled. Realized R differs from nominal R:R, especially with costs, stop gaps and timeouts.

Temporal splits use unique decision timestamps: first 45% fit, next 15% probability calibration, next 20% validation, last 20% historical test. Opposing sides stay in the same split and all labels crossing the next split are purged. Calibration never sees validation or test labels. Threshold grid: 0.15/0.20/0.25/0.30/0.40/0.50/0.60/0.70. At most 432 model/stop/TP/timeframe/threshold trials create substantial validation-overfitting risk.

Selection uses validation ONLY, at assumed base cost 0.50: expectancy_R − 0.1 × max_drawdown_R / sqrt(trades), at least 100 validation trades, positive selection score. One position at a time is enforced; simultaneous sides are chosen using model probabilities, never future returns. One finalist per entry frame is locked before its test results are computed; no replacement is selected after seeing test results. Test cost sensitivity, nominal versus realized payoff, win rate, TP rate, timeout/tie rate, R drawdown and number of trades are reported. These are simulated historical returns on real prices, NOT actual trading results.

The historical test dates have already been examined in earlier research versions. New untouched future or independently reserved tick data is required. A missing/negative candidate is an honest result; the workflow does not manufacture a winner or expand the grid until a profitable backtest appears. No live prediction or order endpoint is activated. Research summary persists at `histdata-research/research/sniping_report.json`, with model/calibration files only when a candidate passes the prespecified validation gate.

Before adapting this to the user's actual short-stop execution, obtain the broker/symbol/account type, typical stop distance in USD/oz, order type, spread/slippage/fees, stop-level constraints and a written entry setup. Do not request passwords or API tokens in chat. HistData Generic ASCII ticks include both Bid and Ask and can be investigated for a quote-level validation phase; BID-only M1 is insufficient to certify a very short stop strategy.


## Dow + EMA34/89 + TDI research

`python src/dow_ema_lab.py` compares multi-frame Dow M30 / EMA-pullback M15 / TDI-break M5 against all rules on M5, M15, and M30. Dow uses two higher/lower confirmed highs AND lows (strict 2-left/2-right pivots, delayed until confirmation). EMA34/89 must align and both slope with the trend. One of the three prior candles must intersect the EMA zone. Trigger requires a completed TDI green/red cross AND a close beyond the prior three candles on the same bar. TDI is RSI13 with SMA2 green/SMA7 red.

Entry is the next observed M1 open; stop is the last confirmed entry-frame swing plus an assumed .20 USD/oz buffer. Compare fixed 3R/5R/8R, 60-minute timeout, one position at a time, conservative ambiguous-minute losses and adverse stop-gap fills. EMA89 warmup uses complete observed bars; five consecutive complete entry-frame bars required for trigger/swing confirmation. Historical BID-only proxy with .20/.50/1.00 USD/oz assumed round-trip costs is not a broker fill reconstruction.

Common chronological calendar split 60/20/20 with label purging; no fitting. Validation selects only with at least 100 trades and positive expectancy-minus-drawdown score before test metrics are computed. All configurations are reported for transparency, not reselected on test. The historical test interval was used in prior experiments and is exploratory, not untouched confirmation. Outputs and trades are in `output/dow_ema`; manual/push Actions workflow uploads them, and persists report on `histdata-research`. No trading, no live strategy promotion.


## FVG / SMC combination research

`python src/smc_lab.py` compares nine fixed hypotheses on M5/M15/M30, TP 3/5/8R, and 60/180-minute horizons (162 configurations). These include the same-frame Dow/EMA/TDI baseline, FVG alone, FVG+EMA, FVG+EMA+TDI, sweep→BOS, sweep→BOS→FVG, plus EMA, plus EMA/TDI/Dow, and sweep→BOS→order-block+EMA. No institutional order-flow inference is claimed.

FVG uses a strict three-candle gap of at least .20 USD/oz and middle candle in the gap direction. Only the first later retest of the newest zone is considered, requiring a rejection close beyond the proximal edge. Zones expire after 12 bars and are invalidated by a wick beyond the distal edge; missing bars clear zones. Sweep exceeds a prior 20-bar extreme and closes back inside. A sweep must precede a confirmed-swing BOS within six bars; a chain-linked FVG forms within six bars of BOS. Order block is the last opposite candle within five bars preceding that BOS. Entry is next M1 open, not a hypothetical perfect midpoint limit fill; stops use the zone distal edge or sweep extreme plus assumed .20 USD/oz.

Chronological calendar 60/20/20 and purged label horizons; minimum 100 validation trades and positive prespecified expectancy/drawdown score to select before viewing test. All test results are exploratory because this history has been inspected before. Assumed cost sensitivities .20/.50/1.00 USD/oz, overlapping session diagnostics, and SL<=3 USD/oz diagnostics do not certify live broker performance. Tight-stop diagnostics subset existing trades, not a separately simulated capped-stop policy. Reports/trade CSVs are uploaded by `.github/workflows/smc-research.yml`, with summary on `histdata-research`. No orders or production promotion.


## Crow guide reconstruction (not original EX5)

`python src/crow_lab.py` implements an independent Python interpretation of the uploaded SC_MarketStructure v1.10 installation guide. The EX5 is NOT executed or redistributed; signal equivalence, security, and the original indicator's repaint claims are NOT verified. Strict 5-left/5-right confirmed pivots, close-only break once per pivot, first break BOS and opposite-trend break CHoCH. Equal-price ties, active-level replacement, historical initialization and missing-data behavior are reconstruction assumptions requiring comparison to original MT5 buffers.

216 fixed configurations: BOS, CHoCH, CHoCH+EMA34/89, Crow trend+FVG, +EMA, +EMA/TDI; M5/M15/M30 entries; 3/5/8R targets; 60/180-minute timeouts; uncapped stops and independently simulated SL<=3 USD/oz policies. For FVG entries, Crow context uses M15 for M5, M30 for M15, and M30 for M30. FVG entries inherit causal first-retest/rejection rules; TDI is green/red alignment. Direct entries use opposite active swing stop; FVG uses distal zone edge, with assumed .20 USD/oz buffer. No artificial stop compression.

Common calendar 60/20/20 split, purged label horizons; validation requires >=100 trades and positive expectancy/drawdown score, selection locked before test. Reused historical BID data and assumed costs .20/.50/1.00 USD/oz are exploratory simulations, not broker fills or actual returns. Reports and test trade CSVs are saved by the Crow workflow; no auto trading or live promotion.


## Active collection policy: Gold-API only (2026-10-29)

HistData fetch workflows are paused: weekly history schedule removed and all HistData research jobs require repository variable HISTDATA_FETCH_ENABLED=true to resume. Existing research data is retained. Gold-API collection runs at minutes 17 and 47 as scheduler catch-up attempts under ONE durable 10-request rolling-3605-second OHLC/history budget; these attempts do not each receive a separate quota. Errors and aborted batches consume reservations conservatively. External use of the same key is outside this ledger and may cause 429; collection then stops the batch.

Gold-only acquisition has a fixed start six calendar months before activation and an advancing latest-closed-H1 end. M15/H1/H4/D1 existing bars are preserved, latest candles prioritized, at least three slots of a full 10-request batch reserved for recent-to-old backfill. Remaining missing intervals are retried with 24-hour cooldown for interval errors. Provider auth/quota failures stop immediately. Progress, latest/oldest saved timestamps and missing counts persist at gold-data:data/gold_collection_latest.json. Completion requires all expected intervals; sparse endpoints do not count as continuous coverage. No M1/M5/M30 coverage is claimed. This does not trigger HistData training or trading.

Free OHLC returns one requested-range candle per call. Ten calls/hour is at most 240/day, before failures or live upkeep. Six months across four frames therefore takes months; no immediate completion is promised. GitHub schedule delivery can be delayed.


## Updated policy 2026-10-29: two-key rotation and staged backfill

This section supersedes the preceding pause policy. Actions injects GOLD_API_KEY and GOLD_API_KEY_2, deduplicates equal secret values and alternates distinct keys request by request with a durable cursor. The aggregate ledger remains 10 OHLC/history calls per rolling hour until independent quotas are documented; two keys are NOT assumed to grant 20 calls. All credentials stop together on 429. Transient network failures retry after 15 minutes; malformed interval errors after 24 hours. Primary hourly scheduling has a half-hour catch-up attempt under that same ledger.

Backfill priority: October 2026 (only completed candles until Nov 1), trailing three months anchored at activation, six months from Apr 29, then ATH extension. Live candle upkeep continues. Every stage reports expected/collected/missing counts. No ATH date is invented: GOLD_ATH_START_UTC may be set to a verified timestamp at or before the six-month start; otherwise ATH extension reports pending_verified_ATH_date. A highest price in a limited downloaded window is not proof of global ATH.

HistData history/training workflow is re-enabled daily and on deployment, and also runs Crow and FVG/SMC reconstruction research after building a validated real-price snapshot. HistData and Gold-API remain separate branches and reports. Other standalone research workflows remain manual opt-in. Backtests reusing the same test interval remain exploratory and never become live orders.

ATH extension anchor configured in the collector workflow: 2026-01-28 00:00 UTC, covering the January 28-29 record-high period. Reference: World Gold Council, Gold Market Commentary January 2026 (published Feb 5), reports the LBMA PM USD record on Jan 28 as of Jan 30: https://www.gold.org/goldhub/research/gold-market-commentary-january-2026 . Existing one-year HistData M1 snapshot independently has its maximum BID high at Jan 28 23:39 UTC. These are distinct price measures; this anchor covers the period and does not certify a single universal spot ATH price or rule out a later record in incomplete Gold-API history.


Separate-account update: the owner confirmed the two keys belong to different accounts. Each account now has its own durable 10/hour ledger, with alternating assignment and at most 20 total/hour for two distinct keys. Unknown legacy requests are charged to both accounts conservatively; the last report's fully identified batch can be split by credential. Shared/IP throttling still stops the whole batch on 429; no retries around a returned limit. Report independent_capacity_observed only when successful calls actually exceed 10 within the observation window. External activity on either account remains outside this collector's ledger.


## M5/M15 basket management lab

`src/basket_lab.py` compares 128 fixed combinations: FVG+EMA34/89+TDI with/without Crow context; M5/M15; single, hedge/unhedge, pyramiding, or bounded pullback averaging; uncapped/<=3 setup-width filter; net basket TP 3R/5R; 60/180-minute maximum hold. Daily HistData workflow reruns this lab separately from Gold-API. Only completed control candles can change positions. Hedge uses opposite TDI green/red state and closes on realignment (max two hedge cycles); original setup structural stop and net -1R basket budget remain hard exits. Scale-in allocates thirds of base size, adds at +0.5/+1R or -0.25/-0.5R when the closed EMA/TDI direction aligns, and never exceeds three core legs. No martingale or indefinite waiting for TP.

Risk denominator is common per entry: setup width times base exposure. Actual deployed risk differs with partial fills; hedge gross exposure may double. Fixed base 0.05 lot assumes 5oz, so a hedge may bring gross lots to 0.10; account illustrations start at USD200 and have no verified margin/stop-out simulation. Assumed round-trip .50 USD/oz charged on EVERY new leg; original structural invalidation also exits while hedged. M1 BID intraminute path remains unknown; ties lose, gaps adverse. Incomplete horizons rejected, split boundaries purged, same calendar 60/20/20; require >=100 validation baskets and positive expectancy/drawdown score. Reports and per-basket CSVs are in output/baskets and histdata-research:research/basket_report.json. Reused history is exploratory; a validation winner alone is not the best future strategy.


## Top-down research hierarchy

`src/topdown_lab.py` compares 128 prespecified configurations of the existing bounded basket manager under baseline, strict top-down, pullback-permitted, and macro-bias policies. The macro-bias policy uses D1 EMA direction, H4 Crow confirmation, H1 EMA or Crow agreement and M30 Crow agreement, separating context from an all-indicators-agree rule. D1/H4 use 17:00 New York-anchored candles with DST and >=95% expected tradable M1 coverage (no synthetic filling). Both require EMA34/89 order/slopes and confirmed close-only Crow N5 direction to agree. H1/M30 strict policy requires the same agreement; pullback policy keeps confirmed Crow structure aligned but permits intermediate EMA retracement. M15/M5 FVG+EMA/TDI provides the actual entry zone and trigger; H1/M30 currently filters structure/direction rather than independently creating an order block.

Only backward as-of CLOSED context bars are available. Latest invalid context blocks entries instead of silently falling back to earlier valid rows. Age bounds D1 4 days, H4 8h, H1 2h, M30 1h; 89 accepted D1 bars needed for EMA warmup reduces samples. Control-candle additions require hierarchy alignment; local TDI reversal can still hedge defensively under the prior bounded rules. Report raw signal funnels, context audit timestamps, validation/test and USD200 illustrative ledger separately. Same purged 60/20/20 calendar, >=100 validation baskets, no test-based selection. Old history is reused and does not establish fresh out-of-sample efficacy. Daily HistData workflow runs this hierarchy separately from Gold-API collection; no new Gold-API timeframes are claimed.


## Three-year evaluation and separate macro warmup

HistData defaults are now HISTDATA_YEARS=3 and HISTDATA_WARMUP_MONTHS=12. Download 50 calendar months (one extra boundary month, three years of evaluation and twelve months of pre-window initialization); the actual latest completed NY session represented by the source anchors the window. Older HistData years may only provide annual ZIPs: keep each original annual archive and derive deterministic monthly ZIPs by copying exact CSV rows by date, recording annual SHA256 provenance. No missing prices are filled, and original conflict quarantine still applies. Stable cached months are not silently overwritten.

Top-down loads the extra year for D1/H4 EMA89 and confirmed structure initialization, but all entry audits, splits, trades and performance begin at the explicit three-year evaluation start. Other labs use the three-year evaluation window only. Basket and top-down reports include year-by-year diagnostics in Vietnam time across development/validation/test with split counts; yearly diagnostics do not select a candidate or bypass validation. Historical calendar splits change when expanding the dataset, so this is not a fresh untouched holdout: previously seen dates remain disclosed. Gold-API acquisition is unchanged and source-separated. Daily research workflow has a 90-minute timeout for the longer source and labs.
