# Can CFTC positioning and NextGen TFT architectures turn Seed 29 Sharpe positive in 2026?

Study ID `tempus-nextgen-2026` · Exploratory · 2026-12-16  
Rust `dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b` · W&B `taltmann0818-wake-forest-university/DeepGreen`

## Question and hypothesis

Test whether adding available credit-market context (`CFTC 043602` Treasury positioning) and NextGen architectural, objective, and calibration upgrades (`T7`–`T13`) to `Seed 29` (`E29`) yields positive 2026 three-session beta-neutral net Sharpe and beats both frozen `T2-17` and frozen `E29`. In `tempus-h3-2026`, `E29` achieved `+7.09%` gross return (`+1.94` gross Sharpe) but `-2.54%` net return (`-0.70` net Sharpe) due to `3.93 bp/day` turnover fees and short-borrow drag (`3.34 bp/day` fees plus `0.59 bp/day` borrow). The null hypothesis is no improvement in 2026 net Sharpe or compounded net return over matched continuation (`Refit29`), frozen `E29`, or `T2-17`.

## Data and timing

Verify the split-adjusted SIP snapshot (`ohlcv.parquet`, `sessions.csv`), reconstructed issuer panel (`reference.json`, `splits.json`), and the verified 2026 H3 cache (`reports/tempus-h3-2026/cache`, sessions `2514`–`2751` with verified `dec16.parquet` exit). Use all eligible common stocks with unique CIK/FIGI identity, 128 consecutive positive-volume sessions, no known action conflicts, and reconstructed XNYS close + 60s decisions.

Credit-market data availability check on 2026-12-16 showed FRED OAS (`BAMLC0A0CM`, `BAMLH0A0HYM2`) starts `2023-12-18` (three-year ICE window) and FINRA TRACE `corporateMarketBreadth` starts `2023-11-29`, whereas `CFTC TFF 043602` (`FutOnly`) covers `2006-06-13` through `2026-12-14` (`624` weekly reports since 2015). Per user direction, use only `CFTC 043602` for rates/credit positioning and defer credit-spread arms until prospective `credit_snapshots` archival coverage meets `Research/tft_credit_markets_experiment.md`. Reconstruct `CFTC 043602` availability conservatively as the Monday `09:30 ET` strictly following each Tuesday (or Monday holiday) `report_date_as_yyyy_mm_dd`, carry forward up to `14` UTC calendar days, and compute `lev_net_oi = (long - short) / open_interest`, `lev_net_oi_chg`, `age_days`, and `missing_flag`. Standardize macro inputs using training-period daily statistics (one observation per date) and exclude macro channels from future decoder steps (`30:33`).

For `T8`, replace `[-5, 5]` feature clipping with `arcsinh(z)` on continuous features and compute three causal static scale covariates at decision `t`: `log(rv20 + 1e-4)`, `log(atr5_raw + 1e-4)`, and `log(close_t * volume_t + 1.0)`, standardized using training-set mean/SD only, plus causal `sigma_20d = rv20.clip(0.005, 0.25)`. For `T10` regime conditioning, compute causal daily cross-sectional medians of unclipped `real_vol_5`, `adx_7`, and `bb_width_10`, plus `CFTC 043602` `lev_net_oi`. Keep all labels (`y` and `residual`) strictly absent from features and future marks excluded from decisions.

## Arms and budget

Compare eight new/updated arms (plus three frozen controls `V3`, `T217`, `E29` from `reports/tempus-h3-2026/`) on the single 2026 H3 beta-neutral path using `seed = 29`:

| ID | Description | Research Basis |
|---|---|---|
| `V3`, `T217`, `E29` | Frozen controls from `tempus-h3-2026` | Baseline controls |
| `T13` | `E29` + causal 3-session-delayed `ACI-GLCP` conformal calibration & `sigma` scaling | `T13` (zero refit) |
| `Refit29` | Matched `2024–2025` continuation of `E29` (`TFT(False)`, `pinball + 0.1*pair`) | Recency control |
| `CFTC29` | `Refit29` + `T10` dead-channel mask + `CFTC 043602` encoder/context conditioning | Credit/Rates + `T10` mask |
| `T12` | `Refit29` + `T10` mask + tail-weighted pinball + `ListNet` + Diff-Sharpe loss | `T12a` / `T12b` |
| `T7T8` | `T7` Differential IMHA + `T8` `arcsinh` & static scale context + vol-scaled targets + `T10` mask | `T7` + `T8` + `T10` mask |
| `T9` | `T9a` Multi-scale causal patch + DCT-II spectral gate + `T10` mask | `T9a` + `T10` mask |
| `T11` | `T11` Cross-sectional induced attention (`CS-MGA`) + `T10` 4-expert regime MoE + `CFTC` | `T11` + `T10` MoE + `CFTC` |
| `NextGen` | Combined `T7T8 + T11` architecture (`Diff-IMHA + arcsinh + static scale + vol-scaled + CS-MGA + MoE + CFTC`, `T9a` & `T12` excluded) | Combined `T7T8` + `T11` |

Budget: up to 12 local trial runs (8 candidate evaluations + up to 4 operational retries), local CPU only, zero paid launches, 4 workers max. Two leads were trimmed after empirical CPU benchmarking: `T14` (`Kronos-small` + `chronos-bolt-small` distillation, measured at `4.47s` per `10` tickers via `DeepGreen --generate-signals`, implying `~150` CPU-hours across `1.2M` training rows plus pretraining overlap with `2024–2025`), and `T9b` (33-step Python-unrolled selective SSM loop, measured at `4.207s/date` or `24.82m/epoch`, vs `0.386–0.598s/date` for `Refit29`, `CFTC29`, `T11`, `T7T8`, and `T12`); `T9` retains vectorized `T9a` (multi-scale causal patches + DCT-II spectral gate).

## Training and splits

Use a single chronological development split prior to the 2026 evaluation path:
- **Train**: `2024-01-02` through `2025-05-30` (session indices `2012`–`2365`, `354` dates).
- **Gap 1**: `5` purged sessions (`2366`–`2370`) + `10` embargoed sessions (`2371`–`2380`).
- **Validation**: `2025-06-23` through `2025-12-10` (session indices `2381`–`2498`, `118` dates; `stop=2504`).
- **Gap 2**: `5` purged sessions (`2499`–`2503`) + `10` embargoed sessions (`2504`–`2513`) before `2026-01-02` (`2514`).
- **Evaluation**: `2026-01-02` through `2026-12-11` decisions (`2514`–`2751`, `238` dates; equity marks `2026-01-05`–`2026-12-16`, `240` sessions; previously released exploratory holdout).

Initialize shared parameters from `reports/tempus-rank-e2e/E29/final.pt`. Train all new arms (`Refit29`, `CFTC29`, `T12`, `T7T8`, `T9`, `T11`, `NextGen`) with `AdamW`, cosine/constant LR (`1e-4` on new modules / `2e-5` on pretrained `E29` blocks, `1e-5` for `Refit29`), gradient norm clip `1.0`, max `4` epochs with patience `2`. Select the best checkpoint per arm strictly on `2025` validation **beta-neutral portfolio / ranking composite** (`val_ic + 0.25 * val_sharpe_proxy`, subject to `val_pinball <= 1.05 * start_val_pinball` and finite monotone outputs), so `2026` never influences model or hyperparameter selection. For `NextGen`, per user direction after Wave 1–2 `2026` replay (`T7T8` `+0.38` Sharpe, `T11` `+0.38` Sharpe, `T9` `-1.36` Sharpe, `T12` `-1.55` Sharpe), combine specifically **`T7T8` + `T11`** (`use_diff`, `use_static`, `use_vol_scale`, `use_csmga`, `use_moe`, `use_cftc`, with `use_ssm = false` and `use_t12 = false`) without `T9` spectral/patch or `T12` losses. Fit `T13` step size `gamma in {0.005, 0.01, 0.02}` and `c_cal` strictly on `2025` validation.

## Replay and tracking

Export each trained model to static ONNX opset 17 (`x`, plus named auxiliary tensors where required) and verify PyTorch-vs-ONNX parity (`<= 1e-5` max abs error, `0` rank flips) and physically truncated prefix invariance on full cross-sections at sessions `2381`, `2514`, `2628`, and `2751` (plus permutation equivariance for `T11`/`NextGen`). Run the identical pinned Rust 3-session beta-neutral long-short stock extension (`Research/tempus_h3_stock.rs`) and pinned Rust `dc529b2` `--no-env --backtest-verify --backtest` (slot 5 = `models.candidate`, slots 0–4 empty) on `2026-01-02`–`2026-12-16`. Keep `5 bp` each-way fees, `3%` annual short borrow, `10 bp` stress, and unresolved-mark stress unchanged.

## Decision criteria

Evaluate `2026-01-05`–`2026-12-16` daily net return, annualized Sharpe (`sqrt(252)`), annualized Jensen alpha (`%`) on matched SPY, max drawdown (`%`), gross/stress/stale returns, and daily H3 RankIC / quintile spread / 80% & 96% empirical coverage separately. Use `10,000` paired 5-session moving-block draws (`95%` CI) comparing each arm against `E29`, `Refit29`, and `T2-17`. Flag an arm as a promising NextGen winner if it achieves **positive 2026 net Sharpe (`> 0.0`)** and **positive net compounded return (`> 0.0%`)**, beats `T2-17`, `E29`, and `Refit29` in both net return and Sharpe with positive lower 95% daily net return bound vs `T2-17` and `E29`, keeps `max |beta| < 1e-8`, passes ONNX parity, prefix invariance, and native chronology checks.

## Risks and limitations

Because the 126 locked 2026 sessions were already opened in `tempus-h3-2026`, this study is strictly exploratory on a spent evaluation period. In addition, stopping the full-combo `NextGen` run to re-specify `NextGen` as **`T7T8 + T11`** (omitting `T9`) after observing Wave 1–2 `2026` outcomes introduces post-hoc selection bias for the `NextGen` arm itself, whereas `T7T8`, `T11`, and the other Wave 1–2 arms remain uninfluenced by `2026` selection. `CFTC 043602` uses reconstructed Monday-09:30-ET availability rather than archived receipt logs. Split-adjusted SIP bars, annual Massive issuer snapshots, missing short-locate/borrow fees, and absent option quote archives remain unverified for live trading.

## Results and provenance

Store all hashes, trial ledger (`ledger.jsonl`), curves, checkpoints, ONNX exports, replay outputs, and summary tables under `reports/tempus-nextgen-2026/`. Publish allowlisted aggregate results to a new W&B report in `taltmann0818-wake-forest-university/DeepGreen` and export `Research/tempus-nextgen-2026-exploratory-<run-id>.pdf` (visibly inspecting every rendered page). Preserve `reports/tempus-h3-2026/` and `reports/tempus-rank-e2e/` intact.
