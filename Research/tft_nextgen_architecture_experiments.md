# Tempus TFT Next-Generation Architecture Experiments (`tempus-v2`)

**Status:** Proposed  
**Design Date:** 2026-12-16  
**Builds On:** `Research/tft_architecture_rl_experiment.md` (`tempus-v1`, Arms `T0`–`T6`), `deepgreen/tft_model.py`, `deepgreen/tft_data.py`, `deepgreen/tft_evaluate.py`, and the pinned CPU ONNX deployment in `DeepGreenAlgo/Models/Tempus_tft/v3.1/`  
**Experiment Tracking:** Weights & Biases (`taltmann0818-wake-forest-university/DeepGreen`)  

## 1. Executive Summary & Baseline Diagnostics

Direct inspection of `DeepGreenAlgo` (`models/tempus-v3-1-t2-17`) and `Project_DeepGreen` (`rebuild/local-research`) shows a clean, leak-resistant pipeline (`x[n, 33, 27] -> log_return[n, 3, 7]`, ONNX opset 17, 286,758 bytes, `5.22e-8` Rust-vs-PyTorch parity) with seven existing experimental arms (`T0`–`T6`). However, six structural bottlenecks remain between the current `TFT(ordered=True)` architecture and 2025–2026 state-of-the-art financial forecasting research:

1. **Severe Quantile Under-Coverage & Volatility Divisor Mismatch:** In fold `tft_3` (`T2-17`), nominal 80% and 96% intervals achieved only **64.8%** and **88.8%** empirical coverage. Because `DeepGreenAlgo` derives 3-session volatility via `max(0.0001, (q98 - q02) / 4.107497821263645)` (a Gaussian tail constant), under-covered intervals systematically understate tail risk and distort the risk-adjusted H3 score (`m / sigma`) that drives daily `ic`.
2. **Zero Cross-Sectional Awareness:** Each ticker passes independently through `TFT`, even though evaluation (`tft_evaluate.py`) is strictly cross-sectional (daily Spearman `ic` of beta-neutralized scores against H3 residual returns, top-minus-bottom quintile `spread_bp`, `turnover`, and `net_bp`).
3. **Hard Clipping & Scale Erasure:** Per-window z-scoring over 30 encoder bars clipped to `[-5, 5]` truncates regime-shift spikes and erases cross-sectional volatility level identity, while fold-global target scaling (`d["y"][tr].std()`) lets high-volatility names dominate pinball gradients.
4. **Softmax Attention Noise & Fixed-Gate Recurrence:** Standard 4-head softmax IMHA allocates residual weight to noisy daily bars, and a single-layer `LSTM(64, 64)` lacks multi-scale frequency separation and input-dependent state gating.
5. **Static Feature Selection & Zeroed Event Channels:** A single `Linear(26, 32) -> ELU -> Linear(32, 26) -> Softmax` treats calm and crisis regimes identically, while the 7 zeroed sentiment/event channels (`sent_*`, `buzz_score_T0`, `pos_ratio_T0`, `neg_ratio_T0`) still receive non-zero softmax mass in OHLCV-only runs.
6. **Uniform Pairwise Ranking vs. Tail-Driven Portfolio Utility:** Arm `T4`'s `0.1 * pair_loss` weights noisy middle-quintile pairs equally with the extreme quintiles that generate `spread_bp` and does not penalize `turnover`.

This proposal defines **eight modular follow-up arms (`T7`–`T14`)** grounded in 2025–2026 financial AI and time-series foundation model research, grouped by ONNX/Rust deployment compatibility.

## 2. Experimental Matrix (`T7`–`T14`)

All arms start from the strongest supervised `tempus-v1` winner (`T3` or `T4`, denoted `T*`) and preserve the exact expanding-fold protocol (`tft_1`, `tft_2`, `tft_3`, 5-session boundary gaps, purged overlapping labels, locked final 126 sessions, seeds `{17, 29, 43}`).

| Arm | Name | Primary Bottleneck Targeted | ONNX / Rust Contract Impact | Research Basis | Priority |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T7** | Differential IMHA (`Diff-IMHA`) | Softmax attention noise on financial bars | **Drop-in** (`[n, 33, 27] -> [n, 3, 7]`) | Differential Attention (Ye et al., 2025); DGT (2025); WEBIST (2026) | High |
| **T8** | Causal `arcsinh` + Vol-Scaled Targets + Static Scale Context | Hard `[-5, 5]` clipping & heteroskedasticity | **Minor adapter sync** (Rust preprocessing) | 2026 TSFM Normalization (`t0`/`Timestral`); `KiT` (2026) | High |
| **T9** | Multi-Scale Frequency-Gated Patch (`T9a`) / Selective SSM (`T9b`) | Single-layer LSTM temporal bottleneck | **Drop-in** (`T9a`); custom/unrolled scan (`T9b`) | `CrossMamba` (2026); `AdaMamba` (2026); `iTransformer-FFC` (2025) | Medium |
| **T10** | Regime-Conditioned Sparse MoE + Active-Channel Masking | Static feature selection & regime shifts | **Drop-in** (optional HMM/regime input) | `Adaptive TFT` (2025/2026); `MERA` (WWW 2025); `Time-MoE` (2025) | High |
| **T11** | Cross-Sectional Market-Guided Attention (`CS-MGA`) | Independent single-stock inference | **Same tensor shape** (requires full date batch `n`) | `MASTER` (AAAI 2024); `TransAlpha` (IJCAI 2026); `Chronos-2` (2025) | High |
| **T12** | ListNet + Tail-Weighted Pinball (`T12a`) / Diff-Sharpe (`T12b`) | Uniform pairwise loss & turnover blindness | **Drop-in** (training-only change) | LTR Stock Ranking (2025); Probabilistic Ranking (2026); Adaptive Sharpe TFT (2025) | High |
| **T13** | Online Adaptive Conformal Quantile Calibration (`ACI-GLCP`) | `64.8%` / `88.8%` under-coverage & Gaussian `sigma` | **Zero retraining** (lightweight Rust post-processor) | `DSCP-QR` (2026); `GLCP` (2026) | Immediate |
| **T14** | Foundation-Model Distillation (`Kronos-small` / `Chronos-2` → TFT) | Limited 164-ticker training priors | **Drop-in** (286 KB student, offline teacher) | `Kronos` (AAAI 2026); `Chronos-2` (2025); `KiT` (2026) | Medium |

## 3. Detailed Experiment Designs

### T7: Differential Interpretable Multi-Head Attention (`Diff-IMHA`)

- **Hypothesis:** Standard softmax attention in `tft_model.py` spreads probability mass across irrelevant noise bars inside the 30-session window. Subtracting a secondary noise-canceling attention map per head sharpens temporal attribution onto regime-turning bars (earnings gaps, volatility breakouts, reversal pivots) and improves H3 `ic` without adding sequence-length overhead.
- **Research Grounding:** Differential attention ([Multi-Axis Heterogeneous Deep Ensemble, WEBIST 2026](https://www.scitepress.org/publishedPapers/2026/153622/pdf/index.html); [Differential Graph Transformer, 2025](https://www.researchgate.net/publication/392941608_A_Study_of_Dynamic_Stock_Relationship_Modeling_and_SP500_Price_Forecasting_Based_on_Differential_Graph_Transformer)) attenuates softmax noise via learnable subtraction of paired attention maps.
- **Architectural Modification (`deepgreen/tft_model.py`):**
  - Keep `WIDTH = 64`, `head_dim = 16`, shared `value = Linear(64, 16)`, and the causal `triu(31)` mask.
  - Pair the 4 attention heads into 2 differential heads (`Q1, K1` and `Q2, K2`):
    $$\text{DiffAttn}(d, h) = \frac{1}{2} \sum_{m=1}^{2} \left(\text{softmax}\!\left(\frac{Q_{m,1} K_{m,1}^\top}{\sqrt{16}}\right) - \lambda_m \, \text{softmax}\!\left(\frac{Q_{m,2} K_{m,2}^\top}{\sqrt{16}}\right)\right) V$$
  - Reparameterize $\lambda_m = \exp(\lambda_{q1}\cdot\lambda_{k1}) - \exp(\lambda_{q2}\cdot\lambda_{k2}) + \lambda_{\text{init}}$ with $\lambda_{\text{init}} = 0.2$ (smaller than LLM defaults given the 33-step context).
  - Apply `RMSNorm` to the merged attention output before the residual GLU gate to stabilize gradient variance across differential heads.
- **ONNX & Rust Compatibility:** Uses only standard `MatMul`, `Softmax`, `Sub`, `Mul`, and `Pow`/`Sqrt` ops (fully supported in ONNX opset 17 and `onnxruntime 1.22.1`).
- **Success Criterion:** Positive Δ`ic` and Δ`net_bp` over `T*` with equal or lower `pinball` and parity `< 1e-6` in Rust.

### T8: Causal `arcsinh` Normalization, Static Volatility Context & Volatility-Scaled Targets

- **Hypothesis:** Clipping standardized inputs to `[-5, 5]` destroys information during genuine tail events, while per-window standardization hides each stock's baseline volatility regime from `TFT`. Replacing hard clipping with `arcsinh`, injecting causal scale statistics as static covariates, and normalizing training targets by causal stock volatility will simultaneously improve cross-sectional ranking and tail calibration.
- **Research Grounding:** 2026 time-series foundation models (`t0`, `Timestral`, `Simons`, `TimeH2O` — [Inside the 2026 Time Series Foundation Models](https://medium.com/@gwrx2005/inside-the-2026-time-series-foundation-models-d3bb7a632df6)) standardize causally and apply `arcsinh(z)` (linear near zero, logarithmic in the tails, preserving sign without hard saturation). Similarly, [KiT (2026)](https://arxiv.org/html/2609.34507v1) uses robust MAD-based scaling to stabilize heavy-tailed financial returns.
- **Modification (`deepgreen/tft_data.py`, `deepgreen/tft_model.py`, `DeepGreenAlgo` Rust adapter):**
  - **Input Transform:** Replace `clip(z, -5, 5)` with `arcsinh(z)` using strictly causal encoder-window median/MAD (or mean/std) statistics.
  - **Static Scale Context:** Compute a 3-element causal static context vector $s_i = [\log(\text{real\_vol\_5}_{i,T} + \epsilon), \log(\text{atr\_5}_{i,T} + \epsilon), \text{dollar\_vol\_z}_{i,T}]$ from the unclipped last encoder bar, project via a small static GRN (`Linear(3, 64) -> ELU -> Linear(64, 64)`), and inject it into the Variable Selection Network and LSTM initial hidden state $(h_0, c_0)$ — restoring TFT's original static covariate enrichment pathway.
  - **Volatility-Scaled Targets:** Train on $y^{\text{norm}}_{i,h} = y_{i,h} / \max(\sigma_{i,T}^{\text{20d}}, 0.005)$ where $\sigma_{i,T}^{\text{20d}}$ is trailing 20-session realized volatility, then multiply predicted quantiles back by $\max(\sigma_{i,T}^{\text{20d}}, 0.005)$ at inference.
- **Ablation Plan:** Run `T8a` (`arcsinh` + static scale context only, global target scale) vs. `T8b` (full volatility-scaled targets) to isolate whether target scaling helps `ic` and `coverage80`/`coverage96` independently.

### T9: Temporal Backbone Upgrade — Multi-Scale Frequency-Gated Patches (`T9a`) & Selective SSM (`T9b`)

- **Hypothesis:** A single-layer `LSTM(64, 64)` struggles to separate 1–3 day mean-reversion noise from 10–30 day momentum regimes. Replacing or augmenting the LSTM with multi-scale patched frequency gating (`T9a`) or a causal Selective State-Space / Mamba block (`T9b`) will improve H3 directional accuracy and reduce prediction turnover.
- **Research Grounding:** [CrossMamba / Hybrid Mamba (MDPI 2026)](https://www.mdpi.com/2674-1032/5/1/15) demonstrates strong stock forecasting using lightweight causal Mamba blocks (`d_model=64, d_state=16, d_conv=2, expand=2`); [AdaMamba (2026)](https://arxiv.org/html/2604.23239v1) and [iTransformer-FFC (2025)](https://www.mdpi.com/2227-7390/14/8/1391) show frequency-domain gating suppresses high-frequency financial noise; [Mamba-LSTM-Attention (2026)](https://www.emerald.com/ijicc/article/doi/10.1108/IJICC-06-2026-0580/1408305/Stock-market-prediction-and-trading-strategy) pairs SSM trend extraction with residual local dynamics.
- **Sub-Arms:**
  - **`T9a` (ONNX-Native Multi-Scale Patch + Spectral Gate):** Parallel causal depthwise-separable convolutions with patch kernels `k ∈ {3, 5, 10}` over `z[:, :30]` plus a learnable low-pass/high-pass spectral gate via real FFT (`torch.fft.rfft` over the 30-step encoder window, or fixed DCT-II matrix multiply for strict ONNX opset 17 compatibility without FFT ops). Concatenate with the `T3` dilated conv branch before IMHA.
  - **`T9b` (Causal Selective SSM / Mamba Hybrid):** Replace `LSTM(64, 64)` with a 2-layer causal selective state-space block (`d_model=64, d_state=16, d_conv=2, expand=2, dropout=0.1`) implemented as an explicit unrolled 33-step scan in PyTorch so it exports cleanly to static ONNX opset 17 without custom CUDA kernels.
- **Guardrail:** Benchmark CPU inference latency in `DeepGreenAlgo` (target `< 2x` `T2-17` latency for a 164-symbol batch) before promoting `T9b`.

### T10: Regime-Conditioned Sparse Mixture-of-Experts (MoE) & Active-Channel Masking

- **Hypothesis:** Equity alpha factors invert across market regimes (momentum works in low-vol trends; short-term reversal dominates high-vol selloffs). Conditioning a small 4-expert sparse MoE on causal regime indicators — while masking the 7 permanently-zeroed event channels out of the Variable Selection Network — will stabilize `ic` across both calm and stressed folds.
- **Research Grounding:** [Adaptive TFT (arXiv:2509.10542, 2025/2026)](https://arxiv.org/html/2509.10542v1) routes subseries to pattern-specialized TFT modules; [MERA (WWW 2025)](https://github.com/marcuswang6/stock-top-papers) and [Time-MoE (2025)](https://ijcai.org/proceedings/2026/580) show sparse MoE layers specialize cleanly across heterogeneous market patterns while keeping active FLOPs low.
- **Architectural Modification:**
  - **Zero-Channel Masking (Immediate Cleanup):** Detect channels with zero variance across the active feature schema (indices 2–8 in OHLCV-only mode) and add `-1e9` to their `selector` logits prior to `Softmax(-1)`, eliminating wasted attention mass on dead sentiment features while keeping the `[n, 33, 27]` tensor shape intact for future news/credit integration.
  - **4-Expert Top-2 MoE Decoder:** Replace the single `Residual` block after IMHA with 4 parallel `Residual` experts (`WIDTH = 64`) and a lightweight gating network `Linear(64 + d_reg, 4)` selecting `top-2` experts per sample, where `d_reg` encodes causal regime features (window `real_vol_5`, `adx_7`, `bb_width_10`, and optionally the causal posterior probabilities from `Models/hmm_v2.pkl` already in `Project_DeepGreen`).
  - **Load-Balancing Loss:** Add auxiliary Switch-style load-balancing loss `0.01 * L_balance` to prevent expert collapse to a single regime.

### T11: Cross-Sectional Market-Guided Attention (`CS-MGA`)

- **Hypothesis:** Because `tft_evaluate.py` scores stocks cross-sectionally against H3 residual returns, a model that sees all `N` tickers on date `t` simultaneously can implicitly remove common market/sector beta, denoise shared shocks, and sharpen relative rankings far better than independent univariate passes.
- **Research Grounding:** [MASTER (AAAI 2024)](https://www.researchgate.net/publication/379293856_MASTER_Market-Guided_Stock_Transformer_for_Stock_Price_Forecasting) uses market-guided feature gating plus alternating intra-stock temporal and inter-stock cross-sectional attention; [TransAlpha (IJCAI 2026)](https://ijcai.org/proceedings/2026/580) introduces cross-sectional denoising and temporal attention gating at $O(NLd)$ memory; [Chronos-2 (Oct 2025)](https://medium.com/@visrow/timesfm-vs-chronos-vs-moirai-vs-timegpt-time-series-forecasting-models-compared-2026-live-demo-3fb1184a68ec) uses group attention across related series to achieve a 79.8% win rate on GIFT-Eval.
- **Architectural Modification:**
  - Leverage `tft_train.py`'s existing date-grouped batching (`8` dates per step, all available tickers per date).
  - After temporal IMHA produces decoder states $H_t \in \mathbb{R}^{N_t \times 3 \times 64}$ for date $t$, apply one **Cross-Sectional Multi-Head Attention + Denoising Residual Block** across the $N_t$ axis (separately for each horizon $h \in \{1, 2, 3\}$):
    1. Subtract the cross-sectional mean embedding $\bar{H}_{t,h} = \frac{1}{N_t}\sum_i H_{t,i,h}$ (explicit cross-sectional demeaning / beta-neutralization inside latent space, inspired by `TransAlpha`).
    2. Apply 4-head self-attention across the $N_t$ stocks (`O(N_t^2)` is tiny for `N_t = 164`: $164^2 = 26,896$ pairs) followed by `GLU` + `LayerNorm`.
  - **ONNX / Rust Deployment Note:** Keeps the exact input/output tensor signature `x[n, 33, 27] -> log_return[n, 3, 7]`, but requires `DeepGreenAlgo` to pass the full daily universe (`n = N_t`) in a single ONNX batch rather than looping symbol-by-symbol. Add a Rust integration test verifying batch-order permutation equivariance.

### T12: Tail-Focused Listwise Ranking (`T12a`) & Differentiable Sharpe-Turnover Objective (`T12b`)

- **Hypothesis:** Replacing `T4`'s uniform pairwise logistic loss with a listwise objective (`ListNet`) and/or a differentiable risk-adjusted portfolio loss directly aligns supervised gradients with top/bottom quintile `spread_bp`, `ic`, and `net_bp`, reducing reliance on noisy RL post-training (`T6`).
- **Research Grounding:** [On Evaluating Loss Functions for Stock Ranking (alphaXiv:2510.14156, Oct 2025)](https://www.alphaxiv.org/abs/2510.14156) finds listwise `ListNet` and position-weighted ranking losses consistently outperform unweighted pairwise losses for portfolio selection; [Beyond Regression: Probabilistic Ranking for Financial Forecasting (OpenReview 2026)](https://openreview.net/forum?id=0F0TtaLoHM) confirms regression error poorly proxies tail-event ranking; [Adaptive Sharpe Ratio-Based TFT (2025)](https://www.researchgate.net/publication/389877674_An_Adaptive_Sharpe_Ratio-Based_Temporal_Fusion_Transformer_for_Financial_Forecasting) shows Sharpe-aligned objectives improve risk-adjusted returns over pure pinball/MSE training.
- **Sub-Arms (Training-Only — Zero Inference Overhead):**
  - **`T12a` (Risk-Adjusted ListNet + Tail-Weighted Pinball):**
    - Compute the model's differentiable risk-adjusted H3 score $z_i = \hat{m}_{i,3} / \max((\hat{q}_{98,i,3} - \hat{q}_{02,i,3}) / 4.1075, \epsilon)$ on each date $t$.
    - Minimize $\mathcal{L}_{\text{ListNet}} = -\sum_i \text{softmax}(r_i / \tau_r)_i \log \text{softmax}(z_i / \tau_z)_i$ (with temperatures $\tau_r, \tau_z$ tuned on validation) combined with pinball loss weighted $1.5\times$ on tail quantiles $\{0.02, 0.10, 0.90, 0.98\}$.
  - **`T12b` (Differentiable Long-Short Sharpe + Turnover Penalty):**
    - Construct smooth portfolio weights $w_{t,i} = \tanh(\alpha \cdot \text{zscore}_t(z_{t,i}))$, normalized to $\sum_i |w_{t,i}| = 1$.
    - Optimize $\mathcal{L} = \mathcal{L}_{\text{pinball}} - \lambda_{\text{SR}} \frac{\text{mean}_t(w_t^\top r_t)}{\text{std}_t(w_t^\top r_t) + \epsilon} + \lambda_{\text{to}} \, \mathbb{E}[\|w_t - w_{t-1}\|_1]$ using consecutive-date mini-batches (`B = 8` sequential trading days) so turnover gradients are exact.
    - Benchmark `T12b` directly against `T6` (PPO RL post-training) on `net_bp`, `turnover`, and seed stability.

### T13: Online Adaptive Conformal Quantile Calibration (`ACI-GLCP`)

- **Hypothesis:** Even with `ordered=True`, finite-sample non-stationarity causes quantile under-coverage (`64.8%` vs. `80%`, `88.8%` vs. `96%` in fold 3). Applying strictly causal online Adaptive Conformal Inference (ACI) with volatility-gated residual localization will restore nominal coverage within `±3%` and produce an accurate `sigma` for `DeepGreenAlgo`'s risk-adjusted ensemble weighting — with **zero model retraining**.
- **Research Grounding:** [Conformal Prediction for Time Series with Deep Sequence Models (`DSCP-QR`, OpenReview 2026)](https://openreview.net/pdf/f1824021a991e781ce76f82573764cb6d4f1cd66.pdf) and [Gate-Localized Conformal Prediction (`GLCP`, arXiv:2607.23165, Jul 2026)](https://arxiv.org/html/2607.23165v1) deliver distribution-free, regime-responsive prediction intervals under non-stationarity.
- **Algorithm (Causal 3-Session Delayed Update):**
  - Maintain a rolling buffer of realized H3 conformity scores $E_{t-3, i} = \max(\hat{q}_{\text{lo}, t-3, i} - y_{t-3, i}, \; y_{t-3, i} - \hat{q}_{\text{hi}, t-3, i})$ scaled by predicted width $\hat{w}_{t-3, i} = \hat{q}_{\text{hi}} - \hat{q}_{\text{lo}}$ (normalized conformity score, strictly using labels available by session $t$, i.e., $t - 3$).
  - Update the effective miscoverage target $\alpha_t$ online via ACI:
    $$\alpha_{t+1} = \alpha_t + \gamma (\alpha_{\text{nom}} - \text{err}_{t-3})$$
    with step size $\gamma \in \{0.005, 0.01, 0.02\}$ separately for the 80% ($\alpha_{\text{nom}} = 0.20$) and 96% ($\alpha_{\text{nom}} = 0.04$) bands.
  - **Ensemble Volatility Fix:** Replace the hardcoded Gaussian divisor `4.107497821263645` in `DeepGreenAlgo` with an empirically calibrated Student-t / conformalized IQR-and-tail volatility estimator $\hat{\sigma}_{\text{cal}} = c_{\text{cal}} \cdot (\tilde{q}_{98} - \tilde{q}_{02})$, where $c_{\text{cal}}$ is fitted strictly on the validation fold to match realized 3-session return dispersion.
- **Immediate Win:** Can be evaluated on existing `T0`–`T6` predictions immediately in `tft_evaluate.py` and deployed as ~40 lines of Rust in `DeepGreenAlgo`.

### T14: Financial Foundation-Model Distillation (`Kronos-small` + `Chronos-2` → Tempus TFT)

- **Hypothesis:** `Project_DeepGreen` already tracks `Kronos-small` and `chronos-bolt-small` in `Models/`, and `Kronos` (AAAI 2026) is pretrained specifically on financial K-line sequences while `Chronos-2` (Oct 2025) adds multivariate group attention. Distilling their zero-shot or fine-tuned H1–H3 quantile distributions into the 286 KB Tempus TFT student transfers cross-market foundation priors while preserving sub-millisecond CPU ONNX inference in Rust.
- **Research Grounding:** [Kronos (AAAI 2026)](https://github.com/shiyu-coder/Kronos) specializes in noisy financial K-line tokenization; [Chronos-2 (Oct 2025)](https://medium.com/@visrow/timesfm-vs-chronos-vs-moirai-vs-timegpt-time-series-forecasting-models-compared-2026-live-demo-3fb1184a68ec) leads probabilistic CRPS (0.634 on LiveHouse-TS) and GIFT-Eval (79.8% win rate) via group attention.
- **Distillation Protocol (Strictly Point-in-Time):**
  - **Leakage Guardrail:** Verify teacher pretraining cutoff dates against `tft_1`–`tft_3` folds; if a foundation model's pretraining corpus overlaps historical fold dates (e.g., 2016–2024), restrict teacher evaluation to post-cutoff dates (e.g., 2025–2026 out-of-sample split) and clearly flag any pre-cutoff folds as contaminated/exploratory only.
  - **Offline Teacher Cache:** Precompute teacher H1–H3 quantile forecasts $\hat{q}^{\text{teach}}$ on training dates using `Kronos-small` (and optionally `Chronos-2` on full date cross-sections).
  - **Student Loss:** $\mathcal{L}_{\text{student}} = \mathcal{L}_{\text{pinball}}(y, \hat{q}) + \beta_1 \mathcal{L}_{\text{CRPS-distill}}(\hat{q}^{\text{teach}}, \hat{q}) + \beta_2 \mathcal{L}_{\text{ListNet}}(\hat{m}^{\text{teach}}, \hat{m})$, with $\beta_1, \beta_2$ annealed from `0.3 -> 0.05` over training epochs so the student adapts to DeepGreen's 164-ticker residual return structure.

## 4. Recommended Execution Roadmap & Promotion Gates

Run experiments in three staged waves to maximize information gain per GPU-hour and avoid conflating architectural, loss, and calibration effects:

| Wave | Arms | Rationale | Compute Cost |
| :--- | :--- | :--- | :--- |
| **Wave 1 (Fast Wins)** | `T13` (ACI-GLCP), `T12a`/`T12b` (ListNet / Diff-Sharpe), `T10` zero-channel mask | Zero or minimal architecture change; directly fixes under-coverage (`64.8%`/`88.8%`) and tests whether supervised portfolio losses beat `T6` RL | Low (hours) |
| **Wave 2 (Core Architecture)** | `T7` (Diff-IMHA), `T8` (Causal `arcsinh` + Vol Context), `T11` (Cross-Sectional `CS-MGA`) | Highest expected `ic` and `net_bp` lift from 2025–2026 financial Transformer literature | Medium |
| **Wave 3 (Backbone & Priors)** | `T9a`/`T9b` (Spectral Patch / Selective SSM), `T10` (4-Expert MoE), `T14` (Foundation Distillation) | Combine best Wave 1–2 winner with stronger temporal backbone and regime/foundation priors | Medium–High |

### Promotion Criteria (Consistent with `tft_evaluate.py`)

An arm is promoted to candidate ONNX export (`Models/Tempus_tft/v3.2/`) only if it satisfies all five gates across the 189 paired test dates (3 folds × 63 sessions, 3 seeds):

1. **Statistical Lift:** Positive mean Δ`ic` and Δ`net_bp` over `T*` with Holm-adjusted 5-session moving-block bootstrap `holm_ic < 0.05` (10,000 iterations).
2. **Calibration Integrity:** Empirical `coverage80` within `[0.75, 0.85]` and `coverage96` within `[0.93, 0.99]` (with `T13` applied if needed) and zero quantile crossings.
3. **Turnover & Cost Discipline:** Daily half-L1 `turnover` does not increase by more than `+0.05` unless `net_bp` (after `5 * turnover` bps cost) improves significantly.
4. **Rust/ONNX Parity:** Exported ONNX opset 17 graph matches PyTorch outputs within `1e-5` absolute log return across a full development fold and runs within `2x` `T2-17` CPU latency in `DeepGreenAlgo`.
5. **Final Lockbox Integrity:** The final 126 sessions remain untouched until the winning Wave 1–3 combination is frozen and pre-registered in W&B (`DeepGreen`).
