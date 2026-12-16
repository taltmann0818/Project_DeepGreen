# Do credit markets improve Tempus TFT forecasts?

**Study** `tempus-credit-v1` · **Status** Proposed · **Design date** 2026-12-16
**Rust** [dc529b2](https://github.com/taltmann0818/DeepGreenAlgo/tree/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b) · **W&B** `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

Test whether spreads, bond breadth and Treasury positioning improve three-session forecasts. A shared series can affect issuer ranks through interactions. Measure calibration and ranking separately. The primary comparison asks whether F beats both A and B on H3 pinball loss.

## Data and timing

Use [the collection guide](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/COLLECTION.md#credit-markets) and open this file under **Local agent → Open Markdown → Start experiment plan**. Export the plan. Preflight checks existing replay only. Refit and evaluate offline.

Freeze universe, features, prices, delistings, sectors, release evidence, snapshot hash, code and cutoffs. Use permitted public data locally. FRED's [ICE series notes](https://fred.stlouisfed.org/series/BAMLH0A0HYM2) describe a three-year window. Use verified vintages or wait for prospective coverage.

### Construct the panel

For each encoder session at 10:15 ET select the latest successful `credit_snapshots` row per source with `known_at <= cutoff`, ordered by known_at and id descending. Corrections enter at receipt. A report date alone never proves availability. For external vintages use the latest of public release, first availability to the study and processing time. Quarantine unknown clocks. Never reconstruct earlier snapshots from today's change field.

| Input block | Encoder values | Guard |
|---|---|---|
| FRED | Investment-grade and high-yield OAS in bp, their two changes, HY minus IG | Multiply source percent by 100 once. Use the gap only on matching dates. |
| FINRA TRACE | All-securities net breadth, change in breadth, log(1 + reported volume) | Breadth is (advances − declines) / (advances + declines). Check stable volume units and exclude subgroup rows. |
| CFTC TFF | Leveraged funds net position divided by open interest, change in this ratio | Use only 043602 Treasury note futures. Treat as rates exposure. No CDS inference. |

Changes compare consecutive available provider observations in the saved snapshot. Carry the latest reading until its report date is over five UTC calendar days old for FRED and FINRA or fourteen for CFTC. Add ten missing flags and four report ages in days. Cap ages at the respective limit plus one and use that cap for absent feeds. Fit scaling on training dates once per date, then fill missing standardized values with zero. Exclude all credit channels from future decoder inputs.

Use the [dated issuer and action controls](../deepgreen/point_in_time.py). Exclude ambiguous listings and unsupported availability clocks from confirmatory results. The local revised SIP snapshot supports exploratory work only.

## Arms and budget

Keep the pinned 27-feature ONNX graph unchanged as a reference. Refit a control using the same 30-session encoder, three horizons, log-normalized Close target, sector encoding and seven verified quantiles. Use only completed bars known by the cutoff. Match preprocessing and pinball loss. Use AdamW at 0.0003, 30 epochs maximum, patience five and seeds 17, 29, 43. Record any reconstruction of training settings.

| Arm | Inputs beyond the refit control |
|---|---|
| A | None |
| B | Missing flags and ages alone |
| C, D, E | B plus FRED, FINRA or CFTC respectively |
| F | B plus all ten values, giving 51 continuous encoder inputs |

Cap development at 54 fits plus 18 locked fits. Record failures, variants, costs, coverage and hashes locally.

## Training and splits

Pair every arm by seed and fold. Run one offline smoke batch first. Assert tensor order, finite outputs and identical prefixes after adding a future correction, a delayed report and an outage. Test a zero denominator, unmatched spread dates and a holiday. Stop on leakage or changed prefixes. Export candidates separately and require worker and ONNX median log-price agreement within 0.00001 on frozen examples.

Require 252 initial fitting sessions, 63 validation sessions, three successive 63-session development folds and a final untouched 126-session block. Reserve additional boundary dates. Expand training chronologically, purge overlapping labels and embargo three sessions at each split. Keep all issuers on one date together. Use only labels available at fit time. Require each feed fresh on at least 80% of dates per block. Below that threshold report coverage and defer the full comparison. Keep missing rows in every arm.

Freeze the [session splits](../deepgreen/splits.py) with the registration. Keep entire dates together, purge crossings and delayed labels, remove shared matters, and fit transforms only on train. Keep the last 126 sessions sealed.

## Replay and tracking

For optional replay use [run_trial](wandb_backtest.py) only with authorized tracking. Return one issuer_id, at, known_at and bounded option_signal per decision using the same frozen forecast conversion. Keep issuer evidence fixed. If tracking is authorized, log aggregate metrics, source coverage and hashes to W&B. Exclude licensed rows and credentials. Require chronology.passed, inspect quarantines, dual ledgers, matched controls, costs, concentration and delayed or widened quotes. Keep paper tables untouched. Replicate before deployment.

## Decision criteria

Primary loss is H3 mean pinball across quantiles on log closes, averaged over issuers within date, then dates and paired seeds. Compare F against A and B. Require at least 1% lower loss versus each on the locked block, with both paired 97.5% intervals for loss reduction above zero using 5,000 moving-block resamples of ten consecutive dates. Require positive improvement in at least two development folds against each. Report H1 and H2 loss, quantile coverage, crossings, daily Spearman IC and quintile spread in stock bp against peer-relative H3 returns. Reject if mean IC falls by more than 0.01 against A. Break down results by training-defined spread quartiles, sector and stale feeds. Treat C through E as diagnostic only.

## Risks and limitations

Report stale or revised feeds and short vintage histories separately. Calendar alignment and shared macro features can create false cross-sectional gains. Defer the comparison if any feed fails the registered coverage rule.

## Results and provenance

Proposed. No registered results. Follow the [report checklist](../AGENTS.md) for the W&B Report and `Research/tempus-credit-v1-<evaluation>-<run-id>.pdf`. Record the reviewed design digest, fold and input hashes, trial ledger and verified links with the run. The separate price-only demo is excluded from this study.
