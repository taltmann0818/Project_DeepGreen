# Do the unfrozen Tempus rankers improve three-session beta-neutral returns in 2026?

Study ID `tempus-h3-2026` · Exploratory frozen replay · 2026-12-16  
Rust `dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b` · W&B `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

Compare each unfrozen seed with v3 and T2-17 on the same eligible dates. Higher net compounded return and Sharpe with a positive paired daily gain favor the ranker. The null is no improvement. Report one continuous period, including the explicitly released dates as directed.

## Data and timing

Verify split-adjusted SIP and reconstructed panel hashes. Use all eligible common stocks with unique issuer and continuous class identity, 128 consecutive positive-volume bars, no known action conflicts, scheduled XNYS close plus 60 seconds. Use late 2025 for context only. Require continuous CIK and FIGI and no action breaks for three-session labels. Forecast all eligible rows before any future price checks. Exclude unavailable next opens without replacement. For missing later marks carry the last observed valuation and flag unresolved expiries. Show a separate total-loss stress on affected capital. No historical receipt or borrow evidence. No 2023 evaluation.

## Arms and budget

| ID | Fixed graph |
|---|---|
| V3 | Pinned Rust frozen graph with original center conversion |
| T217 | Frozen T2-17 |
| E17, E29, E43 | Prior epoch-one end-to-end rankers |

Five paired settings in one period, five evaluations with two operational retries, four hours local, up to four workers and no paid compute. No new fitting or model selection. The user explicitly opened the 126-session holdout for this replay. Record it as spent. This is an exploratory evaluation without a registered plan.

## Training and splits

Freeze prior model hashes, 27-column order and training normalization. No optimizer, stopping, validation or tuning in this evaluation. Evaluate January 2 through December 16 in a single path per user instruction. Use the post-close SIP supplement only for the final exit, checking December 15 overlap and extending the annual directory to the supplemental session. If unavailable, end December 15. All issuers stay together. Purge origins without three remaining sessions. The explicit release supersedes the former test boundary and embargo for this replay. No expanding or adaptive folds.

## Replay and tracking

Score three-session median log returns neutralized against trailing 60-session SPY beta and divided by forecast volatility. Run native Rust --no-env --backtest-verify and --backtest with slot 5 matching models.candidate and slots 0–4 empty. No verified evidence or option quotes, so native options metrics require actual fills. Separately run a Rust bar-based extension using the app's signed rank and beta functions. Check prefix invariance and record aggregate equity, exposures, costs and model hashes.

Every signal opens a new sleeve at next open and exits at the third session close. Hold equal dollars long the highest and short the lowest fifth of scores. Use SPY to offset residual beta. Set initial gross including hedge to one third of prior closing unit-based NAV, leaving unused sleeves in cash. Hold stock quantities fixed and resize each sleeve's SPY hedge at each open using prior-close trailing beta and opening notionals. Missing marks use the previous valuation and last estimable beta. Charge 5 bp each way on all traded notionals without cross-sleeve netting and 3% annual short borrow over 252 sessions. Stress at 10 bp each way. Mark daily including overnight changes. Ignore cash interest and dividends.

## Decision criteria

Report net compounded return, annualized Sharpe (sqrt 252 times mean daily return over sample SD), annualized Jensen alpha (252 times OLS intercept on matched SPY), zero risk-free, peak-to-trough percent drawdown including initial NAV. Use SPY from first entry open to first close then close to close. Compare each seed to both controls on the single path. Report 95% descriptive paired five-session block intervals from 10,000 draws and daily H3 RankIC and quintile spread separately. Flag for follow-up only if all seeds beat both controls in net return and Sharpe with positive lower daily return bounds over the period. Require absolute target beta below 1e-8, complete decisions, prefix agreement and chronology. Unresolved marks preclude promotion.

## Risks and limitations

A price-only replay assumes opening and closing marks are accessible. Shortability, rates, stale prices, liquidity, dividends and corporate actions can materially change returns. Trailing betas drift. Three sleeves share market shocks. Reconstructed clocks and the unknown v3 training cutoff limit relative claims. The released sample cannot be reused as unseen evidence.

## Results and provenance

Keep a new local ledger under reports/tempus-h3-2026. Replace the prior report content at the same W&B report ID VmlldzoxODQ1MTAwMg== as requested and preserve prior local results. Export Research/tempus-h3-2026-exploratory-<run-id>.pdf. Send aggregate metrics and hashes only.
