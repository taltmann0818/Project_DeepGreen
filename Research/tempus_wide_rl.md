# Can broader training and reinforcement learning improve T2-17 over frozen Tempus v3?

Study ID `tempus-wide-rl` · Exploratory, reconstructed clocks · 2026-12-16  
Rust `dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b` · W&B `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

Test whether supervised continuation on all eligible tickers improves daily residual RankIC versus the same continuation on the 164-name core. Then test whether policy updates beat both the broad fit and equal-budget extra supervision. Compare every model with the frozen v3 graph and report the existing T2-17 checkpoint separately. The null is no positive increment at each stage.

## Data and timing

Screen the complete split-adjusted SIP snapshot. All tickers compete for inclusion under the dated common-stock CIK and composite FIGI panel in deepgreen.splits.series. Require 128 consecutive positive-volume bars, unique issuer and class continuity, no known action conflicts and a reconstructed decision at the scheduled XNYS close plus 60 seconds. Require all three cumulative log-close labels with identity continuity to train. Keep missing test labels visible. Use SPY only as the benchmark. Revisions and historical receipt times are unverified. Eligibility varies by date. The current core list supplies a training control and a secondary evaluation slice.

## Arms and budget

| ID | Setting |
|---|---|
| V3 | Frozen ONNX with the pinned Rust encoder-center conversion |
| V3close | Same prices relative to the last close |
| T217 | Original core fold 3 export, epoch 13 |
| Core | Continue T217 on eligible core rows |
| Wide | Same continuation on all eligible tickers |
| Extra | Continue Wide with pinball on the policy dates |
| Rank | As Extra plus a same-date pairwise ranking loss |
| GRPO | Group-relative clipped policy gradient |
| RLOO | Leave-one-out policy gradient |
| REPS | Relative entropy policy search with reward-weighted regression |

Seed 17 only. Ten settings, up to two logged retries for operational errors, serial local fits, at most four parallel feature workers, four hours local budget and zero paid launches. No registration, broker, paper, live or locked use. No substitution of production weights.

## Training and splits

Use the existing T2-17 encoder including recurrent attention. Cache its three 64-wide hidden states from the unchanged 27-column tft_data.tensors order, zero event channels, 30-step encoder, three known calendar weekdays, no sector. Freeze it throughout. Preserve the original training-only target scale. Train the final residual block, median and six other quantile outputs at levels .02/.10/.25/.50/.75/.90/.98 with equal pinball across horizons and levels. AdamW, 0.0003, clip norm 1, up to 30 epochs, patience five, earliest validation pinball minimum. Core and Wide share dates and batches by date, with issuer microbatches allowed for memory.

Extend rl_dev_3 using only 2016–2019 (last origin 2019-12-23) and the 2021-01-19 onward development segment, restarting context after the break. Fit Core and Wide through 2022-06-22 (rl_dev_2 train). Reserve 2022-07-15 through 2022-12-20 for all five continuations. Use 2023-01-13 through 2023-06-23 for selection and 2023-07-18 through 2023-12-21 for one development comparison. Purge five sessions and embargo ten at boundaries. Keep dates intact across issuers. Exclude 2020, 2024 onward and the final 126 locked sessions. Keep future outcomes out of all features.

Post-train the last residual block and median only, with dropout off, translating the frozen bands as in tempus-v1. Bound the H3 shift to one frozen sigma with tanh. Use two passes per date and five epochs, AdamW at 0.00001. Use a Gaussian with 0.25 frozen sigma and eight joint draws. Reward equals residual RankIC plus 0.5 times net spread in 100 bp clipped to ±3 minus 0.25 times H3 pinball relative to Wide on policy dates. Turnover uses the preceding frozen book with exits. GRPO standardizes rewards by date and clips ratios to [0.8,1.2]. RLOO subtracts the other seven draws' mean without group standardization, using unclipped importance ratios. REPS uses normalized exponential weights with temperature chosen for up to 0.5 nat relative entropy versus uniform. Anchor all policies with 0.05 Gaussian KL and 0.1 scaled pinball. Rank adds 0.1 logistic loss on random within-date issuer pairs ordered by residual. Skip undefined groups. Select the lowest validation pinball among safe updated epochs, stop and discard epochs exceeding 0.05 mean train or validation KL or losing ten points of coverage. Fall back to Wide if none qualify.

## Replay and tracking

Log local attempts, elapsed time, hashes, per-epoch rewards, dispersion, KL, calibration and checkpoints. Verify truncated input and prediction prefixes, compare independent ONNX exports within 1e-5 log return and check rankings outside 1e-7 ties. Use the pinned CPU graph, verify Rust parity on sampled tensors. No archived option chains or verified contemporaneous events are supplied. Composite, adaptive replay, chronology and simulated ledgers are inapplicable. Publish only aggregate results and provenance under a new exploratory group.

## Decision criteria

Score all available issuers together by date before matching outcomes. Residualize the H3 median on an intercept and trailing 60-session SPY beta and divide by implied H3 sigma. Compare with H3 stock log return less beta times SPY return. Average daily Spearman correlations, raw IC, equal-weight quintile spreads, net spreads after 5 bp per unit of half-L1 turnover including exits, sign accuracy excluding flats, pinball and 80%/96% coverage. Report crossings. Use 10,000 paired five-session moving block resamples, two-sided 95% intervals and Holm correction for Wide versus Core and each policy versus Wide and Extra. Report other contrasts descriptively. Flag broader training for follow-up with a positive lower IC bound and no worse pinball. For RL require versus both controls +0.010 IC, +1 percentage point direction, +10 bp net, positive lower IC and net bounds, Holm p below .05 for IC, at most 2% higher pinball and two points of added coverage error. Multi-seed stability is unavailable. No promotion.

## Risks and limitations

The original checkpoint already saw part of the early panel. Broad training changes sample composition and effective gradient estimates. The historical v3 training cutoff is unknown. A fixed encoder, one seed, shared validation, overlapping labels, annual identity observations, delisting gaps, thin stocks, unstable tails, proxy costs and the small number of independent dates limit interpretation. The one-step policy does not model execution or portfolio dynamics.

## Results and provenance

Keep the original study intact. Save a separate ledger, split, hashes, predictions and curves under reports/tempus-wide-rl, a new W&B report titled “Exploratory | Can broader training and RL improve T2-17?” and Research/tempus-wide-rl-exploratory-<run-id>.pdf.
