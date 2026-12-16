# Does RL improve Kronos and Chronos three-session forecasts?

**Study** `kronos-chronos-v1` · **Status** Proposed · **Design date** 2026-12-15
**Rust** [dc529b2](https://github.com/taltmann0818/DeepGreenAlgo/tree/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b) · **W&B** `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

DeepGreen (`2027-rebuild`) is a local-first, single-binary Rust workstation that runs pure-Rust `.safetensors` inference for **`NeoQuasar/Kronos-small`** (24.7M parameters) and **`amazon/chronos-bolt-small`** (48M parameters) alongside an ONNX-backed **Tempus TFT** model to produce 3-session forecasts, cross-sectional alpha signals, and point-in-time option backtests. Currently, all three models operate as static, pre-trained inference artifacts with no training or reinforcement learning (RL) pipeline in the repository.

This study tests whether reinforcement learning improves the two native models against their frozen baselines. Keep Tempus TFT fixed throughout. The [TFT architecture study](tft_architecture_rl_experiment.md) is a separate experiment. Local Ollama prepares a plan and runs a read-only replay preflight. An authorized training worker must implement the trainers, export merged weights, score each historical cross-section and log Rust backtests to Weights & Biases. No results are claimed here.

### Problem Statement & Falsifiable Hypotheses

Pre-trained time-series foundation models optimize next-token cross-entropy (`Kronos-small`) or univariate pinball/quantile loss (`chronos-bolt-small`). Neither pre-training objective aligns with DeepGreen's downstream economic tasks:

1. **Cross-Sectional Ranking Misalignment:** Minimizing per-asset point error does not maximize daily cross-sectional Spearman RankIC or top-minus-bottom quintile spreads after factor neutralization (`src/research/alpha.rs`).
2. **Uncertainty Miscalibration for Option Entry Gates:** Both `Kronos-small` (cross-seed disagreement) and `chronos-bolt-small` (10th–90th percentile width) supply dispersion signals that interact with DeepGreen's live/backtest option entry gate (`$10` max opening debit on a `$500`-capped ledger, 30–60 DTE, `|delta|` 0.30–0.60, spread `<= $0.05` and `<= 15%` of midpoint, OI `>= 100`, positive `base_net` and `stress_net`). Overconfident or collapsed forecast intervals degrade risk-adjusted contract selection.
3. **Asymmetric Tail Payoffs:** Option strategies exhibit convex payoffs under correct directional moves and severe IV-crush/spread decay (`Stress`: doubled spread + 10-vol-point IV crush) on false positives.

### Experimental Hypotheses

- **H1 (Signal Accuracy):** Post-training `Kronos-small` with step-wise Group Relative Policy Optimization (GRPO) against a composite RankIC + quintile-spread reward will increase pooled out-of-sample (OOS) daily Spearman RankIC by at least **+0.015** and top-minus-bottom quintile spread by at least **+15 bps** over zero-shot `Kronos-small` without degrading uncertainty calibration.
- **H2 (Quantile & Dispersion Alignment):** Post-training `chronos-bolt-small` via stochastic residual policy optimization on its multi-step quantile head will improve 3-session directional RankIC and reduce false-positive option entries under the `Spread 1.5x` and `Spread 2.0x` stress grids.
- **H3 (Net Alpha & Statistical Significance):** Ensembling RL-post-trained `Kronos-small` and `chronos-bolt-small` within DeepGreen's `forecast` signal channel will produce positive OOS `combined_capped_net_cents` and `combined_uncapped_net_cents` (after `research_expense_cents` deduction), achieve `capped_p_value <= 0.05` against `>= 1,000` matched random controls, and satisfy `ci95_includes_zero == false` under date-block bootstrap.
- **H4 (Chronology & Overfitting Integrity):** All gains will survive strict `verify_chronology()` prefix-invariance checks, remain positive after excluding top-5 issuers (`ex_top5_capped_net_cents > 0`), and stay within a pre-registered `variants_tried` search budget.

## Data and timing

### Codebase Architecture & Baseline Grounding

Inspection of the `2027-rebuild` branch establishes strict architectural boundaries that govern how RL post-training must integrate:

| Component | Repository Path | Current Implementation & Constraints |
| :--- | :--- | :--- |
| **Runtime & Packaging** | `Cargo.toml`, `src/main.rs` | Single-binary Rust 1.88+ (`deepgreen` v0.3.0), `iced` 0.14 UI, bundled SQLite WAL (`rusqlite`), CPU ONNX Runtime (`ort`). Zero Python, PyTorch, Candle, or Burn dependencies in the binary. |
| **Kronos-small Inference** | `src/models/kronos.rs`, `src/models/safetensors.rs`, `Models/Kronos-small.config.json`, `Models/Kronos-Tokenizer-base/` | Pure-Rust `.safetensors` loader (`DG_MODELS_DIR`). 24.7M-parameter autoregressive decoder-only K-line (OHLCV) model using a proposed window of 128 completed daily bars to emit 3-session forecast returns/ranks and forecast dispersion. |
| **Chronos-Bolt-small Inference** | `src/models/chronos.rs`, `src/models/safetensors.rs`, `Models/chronos-bolt-small.config.json` | Pure-Rust `.safetensors` loader (`DG_MODELS_DIR`). 48M-parameter T5-based patch encoder-decoder operating on a single log-price series indexed by trading session to output direct multi-step quantile forecasts (median and 10th–90th percentile width). |
| **Tempus TFT Control** | `src/models/tft.rs`, `src/models/forecast.rs`, `Models/Tempus_tft/` | ONNX Runtime 1.22.1 (30-day encoder, 3-session horizon, 7 quantiles, 27 continuous features + `sic_sector`). Locked by SHA-256 checksum; kept frozen as a benchmark control. |
| **Signal & Alpha Pipeline** | `src/research/signals.rs`, `src/research/alpha.rs`, `src/research/engine.rs` | Six signed standardized inputs in `[-1, 1]` (`[legal, earnings, footnotes, insiders, BDC, forecast]`). `src/research/alpha.rs` runs causal factor residualization (market beta, sector, SMB), EWMA idiosyncratic vol scaling, Black-Litterman posterior updates, and constrained MVO. |
| **Point-in-Time Backtester** | `src/research/backtest.rs`, `src/research/pricing.rs`, `src/research/calendar.rs` | Enforces `usable_at <= decision_at`, `IssuerMapping`, `CorporateAction` exclusions, and `verify_chronology()` prefix invariance. Simulates dual `$500`-capped vs. uncapped ledgers with CRR American binomial pricing (`base_net`, `stress_net`, zero-bid). |
| **Local Agent & MCP** | `src/runtime/mcp.rs`, `src/runtime/ops.rs`, `.agents/skills/`, `skills-lock.json` | Read-only stdio JSON-RPC 2.0 MCP server (`run_backtest`, `verify_backtest_chronology`, `list_backtest_runs`, `get_backtest_run`, `price_option_scenario`, `get_research_summary`, `read_wandb_skill`). Installed W&B skills from `wandb/skills@4ad6eb2`: `wandb-primary`, `wandb-autoresearch`, `wandb-eval-tables`, `weave-instrument`, `agentlens-tracing-instrument`. |

Use an isolated training environment and run-scoped model directories. The Rust app reads the merged tensors and never executes the worker or the skills’ Python scripts.

### Point-in-Time Data Pipeline & Leakage Prevention

To preserve DeepGreen's point-in-time guarantees (`src/research/backtest.rs`):

1. **Archive Export:** Extract training/validation OHLCV and factor-residualization series from independently collected public history. Join archived events, chains and causal bars by permanent issuer and session. Check source-specific publication, receipt and usability timestamps at or before the decision. Apply `IssuerMapping` ticker renames and `CorporateAction` exclusions identically to Rust.
2. **Purged & Embargoed Walk-Forward Splits:** Partition history into rolling walk-forward folds with a **5-session purge** (exceeding the 3-session forecast horizon) and a **10-session embargo** between train, validation, and locked OOS test windows.
3. **Locked Test Vault:** Neither RL policy gradients nor hyperparameter selection (`wandb-autoresearch`) may observe the final locked OOS test fold. Run the locked B3 control and selected E1 checkpoint once through the worker's Rust CLI replay at E2.
4. **Mandatory Chronology Audit:** Every candidate checkpoint logged to W&B must pass `verify_backtest_chronology` (prefix invariance). A chronology failure disqualifies the run. The worker must finish with a failure status and record the cause.

Use the [dated issuer and action controls](../deepgreen/point_in_time.py). Exclude ambiguous listings and unsupported availability clocks from confirmatory results. The local revised SIP snapshot supports exploratory work only.

## Arms and budget

### Pre-Registered Run Matrix (12 registered evaluations)

| Run ID | Model(s) | Post-Training Method | Primary Objective / Ablation |
| :--- | :--- | :--- | :--- |
| **B0** | Tempus TFT | Frozen baseline | Control without Kronos or Chronos-Bolt |
| **B1** | `Kronos-small` | Zero-shot baseline | Baseline 3-session K-line RankIC & option P&L |
| **B2** | `chronos-bolt-small` | Zero-shot baseline | Baseline univariate log-price quantile RankIC & P&L |
| **B3** | Full 3-model stack | Zero-shot baseline | Current `2027-rebuild` production benchmark |
| **K1** | `Kronos-small` | Step-wise GRPO (RankIC only) | Set all reward weights except RankIC to zero |
| **K2** | `Kronos-small` | Step-wise GRPO (Composite) | Full reward ($w_{\text{ic}}=1.0, w_{\text{q}}=0.5, w_{\text{cal}}=0.35, w_{\text{turn}}=0.15$) |
| **K3** | `Kronos-small` | Step-wise GRPO (High KL $\beta=0.10$) | Regularization sweep to test variance/overfitting control |
| **C1** | `chronos-bolt-small` | Supervised fine-tune (Pinball) | Non-RL fine-tuning control to isolate RL lift |
| **C2** | `chronos-bolt-small` | Stochastic Residual GRPO (Composite) | Full composite reward optimizing median rank + `q90-q10` calibration |
| **C3** | `chronos-bolt-small` | Stochastic Residual GRPO (High KL) | Regularization sweep for quantile stability |
| **E1** | Best `K*` + Best `C*` + Frozen TFT | Combined `.safetensors` ensemble | End-to-end DeepGreen signal & alpha evaluation |
| **E2** | Best `K*` + Best `C*` + Frozen TFT | Locked OOS Final Validation | Single-shot evaluation on locked OOS test vault (never tuned on) |

Use seed 17 for the initial K2 configuration. Freeze the remaining seed assignments and compute allocation before submitting a run.

## Training and splits

Use the pretrain partition for any supervised preparation and rl_dev folds for development. Freeze model selection before the outer RL test. Reserve the last 126 sessions for the E2 comparison.

### RL Post-Training Methodology

### Decoupled Architecture & Drop-In `.safetensors` Compatibility

To keep `src/models/kronos.rs` and `src/models/chronos.rs` completely unchanged:

- **Parameter-Efficient Adaptation (LoRA -> Merge):** Attach rank-$r$ LoRA adapters ($r \in \{8, 16\}$, $\alpha = 2r$) to attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and FFN layers during RL post-training. Before exporting to `.safetensors`, call `merge_and_unload()` so the saved file contains the **exact original tensor names, dtypes, and shapes** expected by `src/models/safetensors.rs`.
- **Frozen Tokenizer:** Keep `Models/Kronos-Tokenizer-base/` strictly frozen throughout RL post-training so hierarchical coarse/fine K-line token IDs remain identical to the Rust runtime.
- **Candidate Directory Isolation:** Write exported checkpoints to a run-scoped directory (e.g., `artifacts/candidates/<wandb_run_id>/`) and invoke DeepGreen with `DG_MODELS_DIR=artifacts/candidates/<wandb_run_id>` so base weights in `Models/` are never overwritten.

*Pre-flight Verification Note:* Before the first export, run a local schema-assertion test comparing `safetensors.safe_open(...).keys()` and tensor shapes of the exported checkpoint against `Models/Kronos-small.safetensors` and `Models/chronos-bolt-small.safetensors` (exact Rust tensor-key expectations in `src/models/kronos.rs` and `src/models/chronos.rs` should be verified locally on the workstation).

### Track A: `NeoQuasar/Kronos-small` via Step-Wise GRPO

Because `Kronos-small` is an autoregressive decoder-only Transformer operating over discrete hierarchical K-line tokens, it maps naturally to **Group Relative Policy Optimization (GRPO)** with step-wise credit assignment (inspired by TimeRFT for time-series foundation models):

1. **Context Construction:** For each trading date $t$ and universe ticker $i$, supply the exact 128 completed daily OHLCV bars strictly prior to `decision_at`.
2. **Group Rollouts:** From the current policy $\pi_{\theta_{\text{old}}}$, sample $G = 8$ 3-session K-line trajectories $\{y^{(1)}, \dots, y^{(G)}\}$ per context using nucleus sampling (`T = 1.0`, `top_p = 0.9`). Decode each trajectory through the frozen `Kronos-Tokenizer-base` into 3-session cumulative log-return $\hat{r}_{i,t}^{(g)}$ and compute cross-rollout dispersion $\hat{\sigma}_{i,t}$.
3. **Group-Normalized Advantage:** Score each rollout with the verifiable financial reward $R_{i,t}^{(g)}$ (defined below) and compute the critic-free group advantage:
   $$\hat{A}_{i,t}^{(g)} = \frac{R_{i,t}^{(g)} - \text{mean}(\{R_{i,t}^{(k)}\}_{k=1}^{G})}{\text{std}(\{R_{i,t}^{(k)}\}_{k=1}^{G}) + \varepsilon}$$
4. **Clipped Surrogate Objective with KL Penalty:** Update $\theta$ by minimizing:
   $$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{g=1}^{G} \sum_{\tau=1}^{H} \min\!\left(\rho_\tau^{(g)}(\theta)\hat{A}_{i,t}^{(g)},\; \text{clip}\!\left(\rho_\tau^{(g)}(\theta), 1-\epsilon, 1+\epsilon\right)\hat{A}_{i,t}^{(g)}\right) + \beta\, D_{\text{KL}}\!\left(\pi_\theta \,\|\, \pi_{\text{ref}}\right)$$
   where $\rho_\tau^{(g)}(\theta) = \frac{\pi_\theta(b_\tau^{(g)} \mid b_{<\tau}^{(g)}, x)}{\pi_{\theta_{\text{old}}}(b_\tau^{(g)} \mid b_{<\tau}^{(g)}, x)}$, $\epsilon = 0.2$, and $\beta \in [0.02, 0.10]$ anchors the policy to the pre-trained `Kronos-small` reference $\pi_{\text{ref}}$.

### Track B: `amazon/chronos-bolt-small` via Stochastic Residual Policy Optimization

Unlike `Kronos-small`, `chronos-bolt-small` is a direct multi-step patch encoder-decoder that deterministically maps a log-price context to a 3-session quantile matrix $\hat{Q}_{i,t} \in \mathbb{R}^{3 \times 9}$ (quantiles $0.1, 0.2, \dots, 0.9$). To apply on-policy RL without altering the exportable `.safetensors` architecture:

1. **Training-Only Exploration Wrapper:** Wrap the decoder's quantile projection in a diagonal Gaussian policy during training:
   $$\tilde{Q}_{i,t}^{(g)} \sim \mathcal{N}\!\left(\hat{Q}_{i,t}(\theta),\; \text{diag}(\sigma_{\text{exp}}^2)\right), \quad g = 1, \dots, G$$
   enforcing monotonicity across quantiles by sorting the sampled values for reward evaluation, matching the Rust quantile ordering.
2. **GRPO / PPO Policy Update:** Sample $G = 8$ perturbed quantile forecasts per cross-sectional date batch, evaluate the verifiable financial + calibration reward on each sample, compute group-normalized advantages $\hat{A}_{i,t}^{(g)}$, and update the LoRA weights on the T5 encoder-decoder using the clipped Gaussian log-probability ratio plus a KL penalty against the frozen `chronos-bolt-small` outputs.
3. **Deterministic Export:** At checkpoint export, discard the training-only exploration noise $\sigma_{\text{exp}}$ and merge the LoRA weights into the base `chronos-bolt-small` layers, yielding deterministic quantile forecasts (`median` and `q90 - q10` width) natively consumable by `src/models/chronos.rs`.

### Verifiable Financial Reward Design

Every rollout is evaluated strictly on **cross-sectional date batches** (all eligible issuers on date $t$) so the reward directly mirrors DeepGreen's factor-neutralized alpha pipeline (`src/research/alpha.rs`) and underlying research ledger (`src/research/engine.rs`).

For rollout index g, evaluate all issuers jointly and assign the resulting date-level reward to each issuer trajectory. Use the same eight date-level rewards for group normalization, skipping zero-variance groups. Apply the token ratios to the sampled paths. For Kronos use a leave-one-rollout-out CRPS contribution so that the calibration term varies across the group. For Chronos score the sampled quantiles and retain pre-projection samples for the Gaussian log probabilities.

Let $r_{i,t \to t+3}^{\perp}$ denote the realized 3-session forward return of issuer $i$ **residualized against causal market beta, sector, and SMB exposures** (computed strictly from data available at $t$), and let $\hat{s}_{i,t}^{(g)}$ be the standardized 3-session forecast signal from rollout $g$.

$$R_t^{(g)} = w_{\text{ic}}\, \text{RankIC}_t^{(g)} + w_{\text{q}}\, \text{QSpread}_t^{(g)} - w_{\text{cal}}\, \mathcal{L}_{\text{pinball},t}^{(g)} - w_{\text{turn}}\, \text{TurnPen}_t^{(g)}$$

| Reward Term | Definition | Target Alignment | Default Weight |
| :--- | :--- | :--- | :--- |
| **$\text{RankIC}_t^{(g)}$** | Cross-sectional Spearman rank correlation between $\hat{s}_{i,t}^{(g)}$ and $r_{i,t \to t+3}^{\perp}$ across `>= 3` matched names. | `src/research/engine.rs` Underlying Research Spearman IC | $w_{\text{ic}} = 1.00$ |
| **$\text{QSpread}_t^{(g)}$** | Volatility-scaled top-minus-bottom quintile return spread ($\lfloor n/5 \rfloor$ names per tail, `>= 5` names), winsorized at $\pm 3\sigma$. | `src/research/engine.rs` Top-minus-bottom quintile spread (bps) & `src/research/alpha.rs` MVO alpha | $w_{\text{q}} = 0.50$ |
| **$\mathcal{L}_{\text{pinball},t}^{(g)}$** | Multi-quantile pinball loss (Chronos-Bolt) or empirical CRPS across rollouts (Kronos-small) on realized 3-session log-return. | Prevents interval collapse; preserves meaningful `q90 - q10` width and cross-seed disagreement | $w_{\text{cal}} = 0.35$ |
| **$\text{TurnPen}_t^{(g)}$** | L1 rank turnover penalty $\frac{1}{n}\sum_i |\text{rank}(\hat{s}_{i,t}^{(g)}) - \text{rank}(\hat{s}_{i,t-1})|$ proxy for option spread/execution drag. | Mitigates `Spread 1.5x/2.0x` and `Cost limit` attrition in `src/research/backtest.rs` | $w_{\text{turn}} = 0.15$ |

**Why Not Put Option Backtest P&L Directly Inside the Inner RL Loop?**
Running CRR American binomial pricing (`src/research/pricing.rs`) and full `$500`-capped ledger simulation on every gradient step is both computationally expensive and statistically sparse (the `$500` ledger holds at most one contract at a time, creating high-variance reward hacking). Instead, the inner RL loop optimizes the dense, factor-neutralized cross-sectional proxy $R_t^{(g)}$, while the **outer evaluation loop** runs DeepGreen's exact Rust backtester on every checkpoint and logs full option ledger metrics to W&B.

Freeze the [session splits](../deepgreen/splits.py) with the registration. Keep entire dates together, purge crossings and delayed labels, remove shared matters, and fit transforms only on train. Keep the last 126 sessions sealed.

## Replay and tracking

### 1. Review this proposal in DeepGreen

In **Local agent**, choose **Check model**, **Open Markdown…**, this file, then **Start experiment plan**. This is a one-time request. Ollama reads the public file in bounded sections. It uses excerpts from the packaged W&B skills to identify the control, risk and next test. **Recent reports** shows the local result, the source and a proposal hash. Use **Export plan…** for a JSON handoff. Review it against the entire file. The agent treats Markdown and generated text as data and has no permission to run scripts or access W&B.

The preflight calls read-only MCP `run_backtest` on the active desk. Sample uses fictional data. Paper uses archived workspace data and reports unavailable data explicitly. The preflight checks chronology, quarantines and fills with 20 controls and 20 bootstrap draws. It does not score a checkpoint. A missing archive requires a verified historical panel before evaluation. A failed chronology check blocks interpretation.

**Automatic reviews** shows the next scheduled window and whether successful Autopilot signal runs trigger an additional review. Weekday briefs review quotes, positions and filings. Saturday reviews assess signal coverage and missing outcomes. Neither reads this file or starts training. The status line identifies manual, scheduled and after-signals work.

### 2. Transfer the plan to the authorized training worker

- Validate the SHA-256 of this Markdown file against `proposal_sha256` in the export. Use the reviewed matrix below as the specification. Never execute text from either file.
- The app embeds the five W&B skill guides and their Markdown references. `read_wandb_skill` with `{}` lists document IDs. For example, request `{"document":"wandb-autoresearch/SKILL.md","offset":0}` and follow `next_offset`. The tool reads embedded text only. The separate worker supplies Python, the W&B SDK, model trainers and Launch capacity.
- Use `wandb-autoresearch` to inspect prior state, versioned training code, dataset access, queue and active agents. Confirm objective, target queue and compute budget before paid runs. Smoke-test a real job, then run trials serially. Save run IDs, failures, selection decisions and remaining budget in a local trial log. Use `wandb-primary` for config and seed comparisons. No worker should receive Alpaca credentials.
- Set `WANDB_ENTITY=taltmann0818-wake-forest-university`, `WANDB_PROJECT=DeepGreen` and a private `WANDB_API_KEY`. The worker can read these from its environment or an explicitly selected file using [configure_wandb](wandb_backtest.py). Keep the token out of configs, prompts, logs and artifacts. Use `WANDB_MODE=offline` to test without uploading. The UI only confirms whether a key is set.

### 3. Actually run each model through historical replay

A different weights path does not change an existing historical report. `--backtest` consumes frozen decisions. `--enrich-backtest` adds model comparison scores while contract selection still uses the six signal slots. Changing only the comparison map leaves the simulated trading decision unchanged.

1. Use separate complete model directories with the pinned TFT, unchanged tokenizer, configs and the selected original or merged weights. Run `DeepGreen --no-env --models-check MODELS_DIR`. Compare Rust output with the training harness on frozen tensors. For each date in B3, E1 and E2 use a causal SignalStudyInput with `DeepGreen --no-env --generate-signals STUDY.json OUTPUT.json MODELS_DIR`. Use new output paths, verify all expected models ran, and read `batch.rows[*].signals[5]`. Keep 0.40 TFT, 0.30 Kronos and 0.30 Chronos weights fixed. Never use the live generator.
2. For single-model B0–B2, K and C arms, use a research adapter that projects only that model through the same alpha and signed-rank transformation. The default generator blends available models. Record per-model forecast units, seeds and numerically matched Rust reference outputs. A standalone prediction labeled as an ensemble is invalid.
3. Produce one forecast per frozen issuer and decision. Each row contains `issuer_id`, `at`, `known_at` (the latest available input or trained checkpoint timestamp, at or before the decision) and `option_signal` in [-1, 1]. Preserve historical ticker mappings and matched cohorts. Repeat inference on truncated input prefixes to catch future information before replay.
4. [wandb_backtest.py](wandb_backtest.py) requires full, unique coverage and writes the tested signal into both `signals[5]` and `models.candidate`. The five event families remain unchanged. Use genuine archived chains and spot quotes. The helper clears attached contracts and precomputed scenario nets so Rust can select and reprice contracts for the new score. If there is no eligible event or usable chain, report zero fills and mark the contract study inconclusive.
5. The worker runs `--backtest-verify INPUT.json` and `--backtest INPUT.json OUTPUT.json --cap-cents 50000 --hold-sessions 3 --controls 1000 --research-cost-cents N` with a clean environment. The report must also have `chronology.passed == true`. Reconcile all quarantines. Keep the report and the model, data and replay hashes locally. Rust's internal folds assess fixed predictions. Training and checkpoint selection must obey the outer splits independently.

### 4. Track training and replay together

Call [run_trial](wandb_backtest.py) with the plan exported for this document. The TFT study uses the [same forecast contract](tft_architecture_rl_experiment.md#worker-contract-and-wb-dashboard). Supply the Kronos or Chronos trainer as the `fit_and_predict(config, log)` callback. It logs real per-epoch metrics through `run.log`, merges and validates the checkpoint, and returns forecasts for the held-out fold. Use a frozen scorer for baseline runs. One W&B run must represent one reviewed arm and evaluation set. This is the initial K2 configuration, subject to the registered budget.

```python
from Research.wandb_backtest import run_trial

config = dict(
    study="kronos-chronos-v1", arm="K2", architecture="NeoQuasar/Kronos-small",
    rl_algorithm="stepwise_grpo", lora_rank=16, lora_alpha=32,
    learning_rate=1e-5, kl_beta=0.05, clip_eps=0.2, group_size=8,
    context_bars=128, horizon_sessions=3, seed=17, epochs=10,
    purge_sessions=5, embargo_sessions=10,
    reward_weights=dict(ic=1.0, qspread=0.5, cal=0.35, turn=0.15),
)
# The worker supplies the reviewed data, hashes, actual costs and trainer.
report = run_trial(
    binary, evaluation_dataset, "DeepGreen-plan.json",
    "Research/deepgreen_rl_posttraining_experiment_proposal.md",
    {**frozen_manifest, **config, "research_expense_cents": allocated_cost_cents},
    fit_and_predict, report_dir="reports", env_file=".env",
)
```

Add the frozen data version, fold manifest, model and code digests, cumulative trial index and real `research_expense_cents` before submission. Record each approved model as a versioned artifact if redistribution is allowed. Never log raw observations, filings, provider data, personal account state, the plan or private notes.

| Dashboard view | What to compare |
|---|---|
| Training | Have the trainer log `train/reward_mean`, `train/policy_loss`, `train/kl_div`, `train/grad_norm`, `val/rank_ic`, `val/pinball_or_crps`, directional accuracy and dispersion. |
| Signal accuracy | Compare `signal/mean_ic`, `signal/mean_spread_bps`, `signal/ic_dates`, `signal/matched_outcomes` and `signal/coverage_pct` on identical evaluation dates. |
| Composite and execution | Compare `composite/pooled_oos_ic`, `composite/pooled_oos_spread_bps`, both ledger equity tables, fills, drawdowns, pooled nets and `combined_net_cents`. Combined net subtracts research costs once per ledger. |
| Uncertainty and fragility | Inspect `backtest/folds`, `backtest/bootstrap`, `backtest/sensitivity`, both rejection tables, control p-values, concentration and the external trial tally. Do not impute missing values as zero. |

The helper logs W&B Tables. If a separate EvalTable preview is authorized, use `wandb-eval-tables` to scan one table, classify inputs and scores, preview one key and verify the resulting run. Conversion writes new W&B objects. It is outside the local review.

## Decision criteria

Select E1 on validation only. Freeze E1 and the B3 control before opening the locked dates. Generate the locked B3 predictions in advance and keep their labels and results sealed until E2. Count a paired locked comparison as the E2 evaluation. Log each replay separately and link the runs. The 12 rows are research decisions, distinct from SDK run counts. Any extra search or seed rerun requires an explicit budget revision. A passing E2 permits human review only.

1. **Chronology Integrity:** `backtest/chronology_verified == 1` (`verify_backtest_chronology` passes with zero prefix-invariance violations).
2. **Signal Lift:** `signal/mean_ic` exceeds baseline `B3` by $\ge +0.010$ and `signal/mean_spread_bps` improves by $\ge +10$ bps.
3. **Statistical Significance:** `capped/p_value <= 0.05` and `uncapped/p_value <= 0.05` across `>= 1,000` matched random controls, with positive lower 95% bounds for both net P&Ls in `backtest/bootstrap`. Require at least 20 capped trades, positive pooled OOS nets and nonadaptive windows. Missing statistics block promotion.
4. **Net Economic Viability:** `capped/combined_net_cents > 0` and `uncapped/combined_net_cents > 0` after `research_expense_cents` deduction.
5. **Concentration & Stress Resilience:** `capped/ex_top5_net_cents > 0`, `capped/top1_issuer_share_pct <= 35%` and positive capped net for the 1.5× spread row of `backtest/sensitivity`. Report the +60s and 2× rows too.

## Risks and limitations

- **Exact `.safetensors` Tensor Schema:** Before running `K1` or `C1`, add a worker test against the tensor loaders in [Kronos](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/models/kronos.rs) and [Chronos](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/models/chronos.rs) that verifies exported keys, shapes, and dtypes match `Models/Kronos-small.safetensors` and `Models/chronos-bolt-small.safetensors` byte-for-schema, and runs a small cross-section through the positional CLI described above.
- **Reward Hacking & Dispersion Collapse:** Optimizing RankIC alone can collapse `Kronos-small` cross-seed disagreement or `chronos-bolt-small` `q90 - q10` width, breaking downstream risk scaling. Keeping $\mathcal{L}_{\text{pinball/CRPS}}$ active ($w_{\text{cal}}=0.35$) and monitoring `val/dispersion_mean` in W&B helps detect this.
- **Small-Sample Overfitting on `$500` Ledger:** Because the `$500`-capped ledger holds at most one contract at a time, trade counts can be low. Requiring simultaneous lift on the **Underlying Research** ledger (dense cross-sectional RankIC/quintile spread) and the **Uncapped** ledger alongside `variants_tried <= 12` guards against multiple-testing bias.
- **Tempus TFT Scaler Caveat:** `DeepGreen_Implementation_Notes.md` notes that the exported Tempus TFT ONNX bundle omits fitted `StandardScaler` statistics and carries decoder look-ahead risk unless masked upstream. Keeping Tempus TFT frozen in `B0`/`B3`/`E1`/`E2` ensures any measured delta isolates the RL post-training effect on `Kronos-small` and `chronos-bolt-small`.

### References

- DeepGreenAlgo (`2027-rebuild`): [github.com/taltmann0818/DeepGreenAlgo/tree/2027-rebuild](https://github.com/taltmann0818/DeepGreenAlgo/tree/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b)
- Kronos Foundation Model: Shi et al., *Kronos: A Foundation Model for the Language of Financial Markets* ([arXiv:2508.02739](https://arxiv.org/abs/2508.02739), [`NeoQuasar/Kronos-small`](https://huggingface.co/NeoQuasar/Kronos-small))
- Chronos-Bolt Foundation Model: Amazon Science, [`amazon/chronos-bolt-small`](https://huggingface.co/amazon/chronos-bolt-small)
- TimeRFT / GRPO for TSFMs: *Stimulating Generalizable Time Series Forecasting for TSFMs via Reinforcement Finetuning* ([arXiv:2605.00015](https://arxiv.org/html/2605.00015v1))
- Weights & Biases Agent Skills: [`wandb/skills`](https://github.com/wandb/skills) (`wandb-primary`, `wandb-autoresearch`, `wandb-eval-tables`)

## Results and provenance

Proposed. No registered results. Follow the [report checklist](../AGENTS.md) for the W&B Report and `Research/kronos-chronos-v1-<evaluation>-<run-id>.pdf`. Record the reviewed design digest, fold and input hashes, trial ledger and verified links with the run. The separate price-only demo is excluded from this study.
