# Does FP8 KiT beat Chronos-Bolt and Kronos on three-session US equity forecasts?

Study ID `kit-h3` · Exploratory, unregistered · 2026-12-17  
Rust `dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b` · W&B `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

Test whether a frozen KiT forecast reduces absolute terminal log-return error against both frozen small models on identical decisions. The null is no reduction against at least one control. Stock performance is secondary.

## Data and timing

Verify SIP 20261215 and panel hashes. Use the first 12 eligible names alphabetically in the first 32 DeepGreen core tickers each date. Require continuous CIK and composite FIGI, no competing classes, 128 consecutive positive-volume bars and the panel's context and entry action exclusions. Use XNYS close plus one minute with reconstructed issuer, action and bar clocks. Keep decisions without outcomes, exclude incomplete or action-affected labels from paired scoring and stop on unavailable stock marks. No interpolation. The revised split-adjusted data and annual mappings lack causal publication, receipt and revision evidence.

## Arms and budget

| Arm | Frozen forecast |
|---|---|
| Chronos | Chronos-Bolt small median log close |
| Kronos | Kronos small with base tokenizer, mean of four trajectories |
| KiT | EMA 284M FP8 weight-only ONNX, four paths in two antithetic pairs, four Euler steps, median price |

One local CPU fold, seed 29 with deterministic case offsets, three evaluations plus up to three operational retries, two processes, two hours, $0 paid launches. No reviewed plan, registration or locked test. KiT upstream 78c77f9bb44b7829162644966a2828c95c982d00. US training coverage and control cutoffs unverified.

## Training and splits

No fitting of weights, optimization, stopping, selection, training curves or expanding folds. Chronos uses log closes and Kronos uses OHLCV and amount in pinned order over 128 sessions. KiT uses 64 daily tokens after 64 warm-up bars, log gap, body, upper and lower wick and relative volume with five-day EMA. Fit US MAD scales once on eligible 128-bar windows ending 2025-12-10, purge five and embargo ten sessions before Jan 2. Use US daily IDs and null sector/instrument. KiT's declared pretraining ends Dec 31, 2025. Decisions Jan 2–30, 2026, labels through Feb 4. All issuers share each session. June 17–Dec 15 stays sealed.

## Replay and tracking

Check first and last truncated prefixes against full inputs and predictions. Rank H3 predicted log returns across peers. Replay with slot 5 and models.candidate, 0–4 empty, no verified events or chains. Require pinned --no-env --backtest-verify, chronology and no quarantines. Separately use tempus_h3_stock.rs, equal long/short counts in outer fifths, three overlapping sleeves, next open through third close with daily SPY hedge using 60 trailing returns. Charge 5 bp each way, 3% annual borrow and stress 10 bp. Log only aggregate data and digests online. Local plot uses AAPL on first eligible date, plus pooled horizon forecasts online and locally.

## Decision criteria

Mean daily H3 absolute log error in bp. Require both control-minus-KiT means and lower paired 95% moving-block bounds above zero (10,000 five-session resamples, seed 29, joint intersection rule), prefix and chronology passes and absolute target beta below 1e-8. Failure means keep controls. Also report daily Spearman RankIC, top minus bottom fifth realized log spread, net daily differences, Sharpe, alpha, drawdown and return from unit capital with idle cash, zero risk-free, 252 sessions and matching SPY hours. No trading claims from spreads.

## Risks and limitations

Small alphabetical universe, one reused month, overlapping outcomes, unknown pretraining overlap and few paths limit inference. KiT transfers across markets with a shortened solver. FP8 changes weights. Bar marks omit execution, slippage and actual borrow availability. No promotion without independent validation, authentic quotes and availability evidence.

## Results and provenance

Use reports/kit-h3 for the ledger, manifests and separate results. Publish “Exploratory | KiT FP8 vs Chronos-Bolt and Kronos” and Research/kit-h3-exploratory-<run-id>.pdf. Freeze exact design, plan, input, mapping, split, model, worker and binary hashes before any future registration. A changed design requires a new hash and reviewed plan.
