# Does unfreezing the supervised Tempus ranker improve cross-sectional forecasts?

Study ID `tempus-rank-e2e` · Exploratory with reconstructed clocks · 2026-12-16  
Rust `dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b` · W&B `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

Does the mean daily residual RankIC across three end-to-end fine-tunes exceed frozen v3 and T2-17? The null is no gain against either. Compare with the preceding frozen-encoder Rank for context. Measure the tradability of each score separately.

## Data and timing

Reuse the verified tempus-wide-rl SIP panel and all eligible point-in-time common stocks, irrespective of core membership. Require unique issuer and continuous CIK/class FIGI, exclude action conflicts and gaps, require 128 positive-volume sessions and a reconstructed scheduled XNYS close plus 60 seconds. Train only with three same-identity cumulative log-close labels. Keep all eligible decisions at test and count missing outcomes. Historical revisions and receipt times are unverified. SPY supplies market returns.

## Arms and budget

| Arm | Setting |
|---|---|
| V3 | Frozen pinned Rust prices with original center |
| T217 | Frozen T2-17 export |
| Rank | Previous bounded ranking forecast |
| E17, E29, E43 | Full TFT from Rank weights, seeds 17, 29 and 43 |

Six local evaluations, three new fits, two additional attempts for operational failures. Up to four local workers, four hours, zero paid launches. Exploratory only, no registered plan or promotion.

## Training and splits

Reuse the 27 tft_data.tensors columns in order with no events. Fine-tune the entire 30+3 step recurrent attention model including the selector, LSTM, attention and all seven quantiles. Start from the raw Rank checkpoint and train the decoder directly, removing the inference-only frozen width translation. Minimize mean pinball across horizons and quantiles scaled by the inherited training scale plus 0.1 logistic loss for random same-day pairs ordered by H3 log return less trailing 60-session beta times SPY log return. AdamW 1e-5, norm clip 1, one complete shuffled pass, one update per date with memory splits. Select only the final checkpoint to include every eligible training row. Monitor fixed validation slices during training and evaluate the full validation set at completion.

Combine the earlier fit and continuation blocks of rl_dev_3, 2016–2019 and 2021 through 2022-06-22 plus 2022-07-15 through 2022-12-20. Restart context after 2020. Validate 2023-01-13 to 06-23 and evaluate 2023-07-18 to 12-21. Keep all issuers together, purge five sessions and embargo ten. Exclude 2020 and 2024 onward including all 126 locked sessions. One reused development fold, no adaptive expansion.

## Replay and tracking

Hash inputs, prefix checks, checkpoints and curves. Compare daily beta-neutral, predicted-volatility scaled H3 medians against H3 residuals as before. Use pinned Rust backtest chronology verification and simulation on slot 5 and models.candidate with other slots empty. No verified events, executable option chains or quotes are available. Keep native option ledgers separate and inconclusive. Use a Rust research extension with the app's rank function to measure stock performance. Each day take the top fifth of all available scores equally weighted from next open to that close, cash overnight and for unavailable entries, no replacement. Require valid marks and continuous identity. Deduct 5 bp each way on allocated capital, stress at 10 bp each way. Use matched gross SPY open to close. Unit initial NAV, zero cash/risk-free rate. Report annualized daily sample Sharpe (sqrt 252), annualized Jensen alpha (252 times daily OLS intercept on SPY), maximum peak-to-trough loss percent including initial NAV and compounded return percent. Verify independently. Log aggregate results and hashes only.

## Decision criteria

Require both paired mean IC gains above zero with positive lower two-sided 97.5% five-session moving-block limits (10,000 draws, two comparisons), every seed positive versus both and mean pinball within 2% of both. Report daily spreads gross and net of 5 bp per unit half-L1 turnover, calibration, seed dispersion and stock returns descriptively. Reject incomplete coverage of training names, chronology failures, invalid prices or broken prefix checks. No investment or release decision.

## Risks and limitations

Shared warm starts, changed output parameterization, overlapping targets, prior exposure to this development period, unknown v3 cutoff, missing delistings, split adjustments and small effective sample limit inference. Intraday returns exclude overnight moves and differ from H3. Bars do not establish execution, liquidity or capacity.

## Results and provenance

Store hashes, ledger and results in reports/tempus-rank-e2e. Publish “Exploratory Tempus ranking with an unfrozen encoder” and Research/tempus-rank-e2e-exploratory-<run-id>.pdf. No locked or registered results.
