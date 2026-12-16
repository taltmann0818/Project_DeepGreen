# Can a better Tempus TFT learn more accurate three-session signals?

**Study** `tempus-v1` · **Status** Proposed · **Design date** 2026-12-15
**Rust** [dc529b2](https://github.com/taltmann0818/DeepGreenAlgo/tree/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b) · **W&B** `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

Test two changes in sequence. First give the Temporal Fusion Transformer (TFT) a causal return head that learns the order of issuers within a date. Then use reinforcement learning (RL) to adjust the forecast median where that ordering improves realized, factor-adjusted returns after turnover costs. Keep the two changes only if each adds measurable value on unseen dates.

The primary comparison is **RL versus the same supervised checkpoint**. A higher simulated option profit alone cannot establish signal accuracy. No candidate has been trained or evaluated in this proposal.

## Data and timing

Use independently collected public data and retain publication, receipt, revision and decision timestamps. Require every bar, mapping and event to be known and usable by the decision. Require quote time and receipt by the decision for selection. Future labels are available only after the exit is observed. Use contemporaneous universe membership and causal exposures. Never backfill missing features with later observations. Verify all pretrained model cutoffs before describing a test as unseen.

### What the branch actually scores

The replay contract is pinned to dc529b2. The following details determine the controls.

| Source | Implication for the experiment |
|---|---|
| [Bundle schema](../Models/Tempus_tft/onnx_bundle/config.yaml) and [Rust runner](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/models/tft.rs) | The pinned graph consumes 30 encoder steps, 3 decoder steps, 27 ordered continuous features, sector, sequence lengths and target scale. It returns seven price quantiles per horizon. Rust checks the file length and SHA-256. Preserve that control. Recover the original trainable checkpoint and preprocessing or label the retrained baseline a reconstruction. |
| [Causal feature builder](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/research/signals.rs) | Some columns default to zero, others share event proxies. The scaler falls back to causal window statistics. Future calendar inputs and carried event flags follow explicit rules. Freeze those transformations for comparisons and record nonzero coverage per feature. |
| [Prediction conversion](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/models/tft.rs) | Rust computes H3 log return relative to `exp(target_scale[0])`, the encoder log-price center. It estimates H3 volatility from the log outer-band ratio divided by twice the 98th-percentile normal score, floored at 0.0001. A rolling center can introduce a trend component relative to the last observed close. Test that conversion separately. |
| [Signals](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/research/signals.rs) and [alpha](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/research/alpha.rs) | The default ensemble weights TFT, Kronos and Chronos at 0.40, 0.30 and 0.30, with renormalization for missing models. Freeze both companion forecasts, their seeds and the available universe. Hold beta, sector and size adjustment, volatility scaling, Black-Litterman and optimization settings fixed. Record missing models and exclude mismatched comparisons. |
| [Historical engine](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/research/backtest.rs) | `models` feeds comparison rows. The composite and simulated contract directions use the mean of available `signals`. Replace slot 5 with the tested forecast and preserve slots 0–4. An eligible verified event is still required for the contract study. |

Use the [dated issuer and action controls](../deepgreen/point_in_time.py). Exclude ambiguous listings and unsupported availability clocks from confirmatory results. The local revised SIP snapshot supports exploratory work only.

## Arms and budget

Freeze one training-data manifest, one evaluation calendar and the following arms before seeing results. Keep seeds 17, 29 and 43 paired. Use one run per arm and seed for development, with a single deterministic run for each frozen control. Record separate fold identifiers, checkpoint hashes and training cutoffs. A run can contain multiple independently refitted folds.

| Arm | Change | Comparison and question |
|---|---|---|
| T0 | Pinned ONNX, current conversion | What does the shipped TFT produce? |
| T1 | Same prices, median relative to the last causal close | How much apparent lift comes from the reference price? |
| T2 | Refit a standard TFT with the same features, last-close target and supervised pinball loss | How much comes from retraining? |
| T3 | T2 plus a gated residual branch and ordered quantile head | Does the architecture improve calibration or accuracy? |
| T4 | T3 plus within-date ranking loss | Does supervision improve the ordering of names? |
| T5 | Continue T4 with supervised updates for the RL compute budget | Control for additional training. |
| T6 | Post-train T4 with the policy objective below | Does RL improve on both T4 and T5? |

Run each arm through the same signal transformation and dual-ledger replay. For the ensemble test, fix the winning supervised reference and T6, replace only the TFT contribution, then regenerate the entire date cross-section. Keep standalone and ensemble results in separate run groups. Budget up to 17 development runs, two ensemble replays and a single locked paired evaluation. Count failed trials, retries and exploratory changes in the research log. A change beyond the cap requires a new registration. Smoke and locked results must have their own labels.

## Training and splits

Use expanding folds starting with 504 training sessions, 63 validation sessions and 63 test sessions. Reserve the final 126 sessions unopened. Purge overlapping labels and insert a five-session gap at each boundary. Fit all preprocessing within the training fold. If history is insufficient, label the run exploratory. Rebuild features and predictions on a prefix and compare with the same prefix of the full run. Rust chronology tests protect replay but cannot detect a model trained on future labels.

### Stage 1 · Supervised architecture

Use the [TFT architecture of Lim et al.](https://arxiv.org/abs/1912.09363) as the reference for variable selection, recurrent context, gated residual layers and interpretable attention. For T2–T4 start with width 64, four heads, one LSTM layer, dropout 0.1, AdamW at 0.0003, gradient norm cap 1, at most 30 epochs and patience 5 on validation pinball loss. These are proposed settings. They are not recovered production hyperparameters.

- Define the target at horizon h as `log(close[t+h] / close[t])` for h in 1, 2, 3. The reference close must already be observable at decision time. Keep delistings, ticker changes and missing labels visible in coverage.
- In T3 add a parallel causal convolution over the selected encoder inputs, kernel 3 and dilations 1, 2 and 4. Left-pad only. Fuse its final state with each decoder state through a learned sigmoid gate. A residual connection lets the TFT ignore the extra path. Log parameter count, latency and the gate distribution.
- Predict a median and three positive softplus increments on either side, accumulated outwards in log-return space. Use quantiles 0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98 for the research head. Verify the original quantile metadata before comparing interior bands. Convert to prices using the causal close. Test positivity, order and finite values at all three horizons.
- T4 minimizes mean pinball loss across horizons plus 0.1 times a pairwise logistic loss on H3 median scores. Use same-date pairs with unequal realized residual returns, average within date and then across dates. Standardize losses by training-only scales. Do not use other dates in a pair.

Keep candidate exports in run-specific directories. A candidate that requires a last-close reference needs an explicit research adapter. Never overwrite the pinned graph or bypass its digest check. Compare worker inference and a separate ONNX export on frozen tensors, with maximum absolute log-return error 0.00001 and identical ranks outside ties. Production integration is a separate review.

### Stage 2 · RL on the TFT itself

Use a one-step contextual bandit on historical date batches. Sample fresh actions from the current policy on the training split. No broker interaction or logged trading policy is needed. The clipped objective follows [Schulman et al.](https://arxiv.org/abs/1707.06347).

**State and action.** Initialize T6 from T4. Freeze the feature selector, encoder, interval widths and a reference copy of T4. Train the final TFT decoder residual block and median projection. For each issuer sample a latent Gaussian centered at its current H3 median, with fixed standard deviation 0.25 times its frozen H3 volatility. Bound the shift from the reference median to one frozen volatility using tanh. Translate the entire H3 band by that shift. At evaluation use the policy mean with the identical transformation. Anchor H1 and H2 with supervised loss.

**Credit assignment.** Draw eight independent cross-sections per date. Pass each through the same causal risk adjustment and signed rank mapping. Let IC be Spearman correlation with realized H3 residual returns, S the equal-weight top-minus-bottom quintile spread in stock bps and T the half-L1 change of normalized tail weights against the preceding frozen decision. Include exits to zero. Pre-register a research cost proxy of 5 bps per unit turnover. For comparable scales use

```text
R = IC + 0.5 * clip((S - 5*T) / 100, -3, 3)
    - 0.25 * (H3 pinball / frozen training pinball)
```

Use a positive floor on the denominator. Exclude dates with fewer than ten matched issuers or undefined ranks from policy updates and report exclusions. Normalize the eight rewards within date and skip zero-variance groups. Apply that common advantage to the mean of per-issuer clipped likelihood surrogates, using pre-tanh Gaussian log probabilities and detached samples. Clip ratios to [0.8, 1.2]. Add 0.05 times mean KL to the frozen reference and 0.1 times the normalized supervised objective. Use learning rate 0.00001, two passes per rollout batch and at most five epochs. Stop on nonfinite values, validation coverage collapse, or mean KL above 0.05 nats. Do not use realized option P&L to update the model.

Freeze the [session splits](../deepgreen/splits.py) with the registration. Keep entire dates together, purge crossings and delayed labels, remove shared matters, and fit transforms only on train. Keep the last 126 sessions sealed.

## Replay and tracking

### Start in Local agent

1. Choose **Check model**, then **Open Markdown…** and select this file. Use public research only. Choose **Start experiment plan**. The active desk determines whether the preflight uses the fictional sample or workspace archive.
2. Inspect the replay source, chronology, quarantines and fill counts under **Recent reports**. The preflight uses 20 controls and 20 bootstrap iterations on existing data. It can diagnose a missing archive or failed chronology. It cannot measure a new TFT. Use **Export plan…** to save the local JSON handoff.
3. The local Ollama agent consults the embedded `wandb-autoresearch`, `wandb-primary` and `wandb-eval-tables` guidance. It summarizes long Markdown in sections. Match the exported SHA-256 against the full proposal before implementing the experiment. Treat model text as advice. Never execute Markdown, model responses or shell snippets from a report.
4. A separate authorized training worker implements the model and owns W&B access. Use [the experiment helper](wandb_backtest.py) for historical replay and dashboard logging. The desktop never starts Python, submits jobs, approves evidence or uploads the plan. Scheduled reviews do not start trials.

### Worker contract and W&B dashboard

Use [W&B Autoresearch](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/.agents/skills/wandb-autoresearch/SKILL.md) to check the actual code artifact, dataset access, active Launch agent, queue, prior runs and available compute. Agree on the queue and budget, smoke-test one small job, then proceed serially. Use [W&B Primary](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/.agents/skills/wandb-primary/SKILL.md) to compare the grouped results and verify logged metrics. Keep a local trial ledger with run IDs, variants tried, decisions and remaining budget. The CLI report's default variant count cannot track the external search.

Supply the worker's `WANDB_API_KEY` privately and use `WANDB_ENTITY=taltmann0818-wake-forest-university` and `WANDB_PROJECT=DeepGreen`. Use an isolated worker with `wandb` and `python-dotenv`. The helper accepts an explicit file and reads only those three settings without interpolation. Process settings take precedence. Set `WANDB_MODE=offline` for integration tests. Never send keys, filings, raw quotes, accounts, orders, prompts or collected datasets to W&B.

The packaged [run_trial function](wandb_backtest.py) checks the proposal hash before starting W&B, calls the worker's trainer, runs Rust replay, saves the full report in a new local file and logs aggregate results. It finishes the run with an error on failure. The trainer must implement `fit_and_predict` and produce genuine epoch metrics and causal forecasts. Each forecast contains `issuer_id`, `at`, `known_at` (latest input or checkpoint availability in Unix seconds) and `option_signal` in [-1, 1]. The callback signature is `fit_and_predict(config, log)`. Call `log(metrics)` for each epoch and return an iterable of forecast rows. Use the Rust alpha pipeline's signed rank mapping for the last field. Fit only on authorized train dates. Feed the worker a frozen evaluation-only BacktestDataset with unique issuer and decision pairs and archived option chains. Preserve the report locally.

```python
from Research.wandb_backtest import run_trial

# The training worker supplies the reviewed inputs and fit_and_predict.
config = {
    **frozen_manifest,
    "study": "tempus-v1", "arm": "T6", "architecture": "TFT-causal-conv",
    "seed": 17, "learning_rate": 1e-5, "epochs": 5, "group_size": 8,
    "research_expense_cents": allocated_cost_cents,
}
report = run_trial(
    binary, evaluation_dataset, "DeepGreen-plan.json",
    "Research/tft_architecture_rl_experiment.md", config, fit_and_predict,
    report_dir="reports", env_file=".env",
)
```

Pass a reviewed numeric and identifier-only config including study, architecture, arm, seed, fold manifest hash, model and code hashes, dataset version, learning rate, epochs, costs and trial index. Use a different run for each replay. See [W&B experiment tracking](https://docs.wandb.ai/support) and the [SDK](https://github.com/wandb/wandb). Do not substitute random accuracy or loss.

The helper rejects late, missing and duplicate predictions. It writes the score into both `models.candidate` and `signals[5]`, discards stale attached options and cached scenario nets, runs `--backtest-verify` and `--backtest` with 1,000 controls, and checks the report again. Supply the same archived chains and valid spot quotes to every arm. Keep the digest for reproducibility. No chain means no contract evidence.

| Dashboard section | Keys and interpretation |
|---|---|
| Learning curves from the trainer | Log `train/loss`, `train/reward`, `train/kl`, `val/direction_accuracy`, `val/pinball`, `val/coverage80`, `val/coverage96` per epoch. Log held-out paired IC and spread deltas, confidence limits and turnover separately. |
| Signal versus composite | Compare `signal/mean_ic`, `signal/mean_spread_bps`, matched outcomes and coverage against `composite/pooled_oos_ic` and `composite/pooled_oos_spread_bps`. Rust's excess-return metrics differ from the trainer's factor-adjusted metrics. |
| Historical ledgers | Compare `capped/` and `uncapped/` series for trade count, net cents, drawdown, pooled OOS cents, combined net cents, p-value and concentration. Only combined net subtracts research expense. Compare equity tables separately. |
| Validation | Inspect `backtest/folds`, `backtest/bootstrap`, `backtest/sensitivity`, both rejection tables, chronology, quarantine counts and adaptive windows. Missing statistics stay missing. Use [Eval Tables](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/.agents/skills/wandb-eval-tables/SKILL.md) only for an authorized preview after a read-only scan. |

The [companion study](deepgreen_rl_posttraining_experiment_proposal.md) uses this same replay contract while keeping Tempus frozen. Keep the two trial budgets and model selections separate.

## Decision criteria

For each arm compute paired daily IC and quintile differences on the common universe, H3 median directional accuracy against realized price direction (exclude zero moves), pinball loss, 80% and 96% coverage, turnover and net factor-adjusted spread. Report dropped observations. Use 10,000 paired five-session block resamples of dates, keeping issuers together and averaging paired seeds within date. Control the family of development comparisons with Holm adjustment. Never tune on the locked dates.

**Keep T3 over T2** only if mean IC rises by at least 0.005 and pinball loss does not worsen. Require positive incremental IC from T4. **Keep T6 over both T4 and T5** only if IC rises by 0.010, direction accuracy by one percentage point and net residual spread by 10 bps or more, with positive lower 95% paired bounds for IC and spread. Require no more than two percentage points of added coverage error, no more than 2% higher pinball loss and positive spread lift in at least two seeds. Otherwise retain the simpler eligible arm. Thresholds are research choices, not expected returns.

Treat historical contracts as a separate test. Require passing chronology, explained quarantines, at least 20 capped trades, nonadaptive windows, positive pooled OOS nets, positive combined nets after expenses, both control p-values at most 0.05 and positive lower bootstrap bounds on both P&Ls. Inspect cost, liquidity, direction, maturity, missing quotes, corporate actions and unfilled limits. Require top issuer share at most 35%, positive ex-top-five capped net, and survival at +60 seconds and 1.5× and 2× spreads. Sparse or zero fills are inconclusive. Simulations never enter Alpaca Paper.

## Risks and limitations

Document reconstructed preprocessing, incomplete peer groups, model cutoffs and missing quote evidence. An apparent gain from a new reference price alone cannot establish an architecture or RL effect.

## Results and provenance

Proposed. No registered results. Follow the [report checklist](../AGENTS.md) for the W&B Report and `Research/tempus-v1-<evaluation>-<run-id>.pdf`. Record the reviewed design digest, fold and input hashes, trial ledger and verified links with the run. The separate price-only demo is excluded from this study.
