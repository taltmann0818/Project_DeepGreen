# DeepGreen research

This workspace builds local US equity history for Kronos, Chronos-Bolt and the frozen Tempus TFT. The [experiment proposal](Research/deepgreen_rl_posttraining_experiment_proposal.md) and [worker](Research/wandb_backtest.py) follow [DeepGreenAlgo at dc529b2](https://github.com/taltmann0818/DeepGreenAlgo/tree/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b). Only the Rust binary runs the historical options backtest.

## December 2026 snapshot

[Local Parquet](data/sip-20261215/snapshot/ohlcv.parquet) · [Manifest](data/sip-20261215/snapshot/manifest.json) · [Coverage](data/sip-20261215/snapshot/coverage.csv) · [W&B data audit](https://forge.coreweave.com/wandb/taltmann0818-wake-forest-university/DeepGreen/runs/5b879frv)

The local SIP snapshot contains **28,298,147 daily bars for 25,280 symbols** from January 4, 2016 through December 15, 2026. All 164 Rust core tickers have at least one complete 128+3 window. Across the whole file, the default reader can draw 19,443,148 overlapping windows from 17,309 single-entry symbols before fold boundaries or issuer checks.

Of 43,251 requested symbols, 17,970 returned no bars and Alpaca rejected `OPP-C`. An additional 1,697 directory entries had unsupported identifiers or spellings. The file retains 2,154,587 zero-volume rows. Their windows and symbols with multiple directory entries are excluded by the default training iterator. The files are local and Git-ignored. The W&B audit records the original digest, and future downloads may contain revisions.

## Local setup

Use Python 3.11 from the repo root. The virtual environment, data, runtime, reports and W&B cache stay out of Git. Select `.venv/bin/python` in PyCharm for interactive work.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m unittest discover -s tests -v
```

The lock records the tested environment. `requirements.txt` lists the direct dependencies. Put credentials in a private `.env` using [the blank template](.env.example). Do not source the file. Data collection uses read-only requests with Alpaca data credentials or the paper pair when the data pair is blank. No account, position or order requests are needed. The optional supplement uses a Massive key for delisted US listings.

## Build a snapshot

```sh
folder=data/sip-20261215
.venv/bin/python -m deepgreen.download "$folder" --start 2016-01-01 --end 2026-12-15 --feed sip --supplement
.venv/bin/python -m deepgreen.build "$folder" --supplement
```

Both dates are inclusive. The default end is yesterday in New York. Run the same download command after interruption to reuse the frozen directories and completed batches. Use a fresh folder to change dates, refresh vendor revisions or switch feeds. Run one writer per folder. Omit `--supplement` from **both** commands for Alpaca's asset directory alone.

* **Universe.** Capture active and inactive Alpaca US equities, including funds and other listed instruments. The supplement adds missing US symbols from [Massive's inactive directory](https://massive.com/docs/rest/stocks/tickers/all-tickers), [Alpaca name changes](https://docs.alpaca.markets/us/reference/corporateactions-1) and [164 core names](deepgreen/core.txt) from the pinned Rust `MAIN_UNIVERSE_ENTRIES`. This is a candidate pool. Reconstruct date-specific eligibility before ranking. Never substitute the current live top 150 for past membership.
* **Bars.** Request [Alpaca historical bars](https://docs.alpaca.markets/us/reference/stockbars) with `1Day`, `adjustment=split`, and `asof=-` to keep historical symbols separate. SIP provides the longer consolidated history. Use `--feed iex` for the feed used by the pinned live generator. Do not mix the feeds. Split adjustments are retrospective and do not include dividend returns.
* **Identity.** Asset placeholders and unsupported symbol spellings are recorded in `excluded.json`. An Alpaca `_DELISTED` suffix is removed for lookup. The directories can miss delistings or reuse tickers. Never treat a symbol or a current asset ID as proof of historical issuer continuity. Name changes are lookup evidence only.
* **Quality.** Reject duplicate keys and incomplete downloads. Quarantine invalid candles or off-calendar bars in `invalid.csv` when present. Preserve zero-volume observations and gaps. No filling or interpolation. Large reverse splits can leave extreme levels and rounded volume. Apply action checks before using returns.

The frozen output lives under `$folder/snapshot/`.

| File | Contents |
| --- | --- |
| `ohlcv.parquet` | One Zstandard-compressed file with each symbol in one row group, ordered by session within symbol. |
| `coverage.csv` | Every requested symbol, status, first and last session, count, gaps, invalid rows, zero volume, directory matches and complete windows. |
| `sessions.csv` | Scheduled closes and per-session counts for all symbols and those with positive volume. |
| `manifest.json` | Query, SHA-256 hashes, coverage totals and core names without bars. |
| `excluded.json` | Directory entries excluded before bar requests. |

`session` is the New York date. `session_index` counts XNYS sessions from zero within the snapshot. `at` is the provider's midnight label in Unix seconds. `close_at` is the scheduled close including early closes and `received_at` records batch collection time. Neither the label nor the scheduled close establishes historical publication or usability. OHLCV, optional VWAP and `amount = vwap * volume` are doubles matching the Rust bar interface.

## Read data for experiments

```python
from datetime import date
from pathlib import Path
from deepgreen.dataset import verify, windows

snapshot = Path("data/sip-20261215/snapshot")
manifest = verify(snapshot)
examples = windows(snapshot, symbols={"AAPL", "MSFT"}, start=date(2016, 1, 1), end=date(2020, 12, 31))
symbol, origin, ohlcv, future_log_returns = next(examples)
assert ohlcv.shape == (128, 5) and future_log_returns.shape == (3,)
```

The simple iterator above illustrates the raw snapshot. Use the panel loader below for issuer and action checks. Both require consecutive positive-volume sessions. The three labels are cumulative log returns from the last context close. Group by origin across eligible issuers before computing cross-sectional rewards.

`deepgreen.dataset.study(snapshot, decision_at=unix_seconds, sectors=sector_by_symbol)` returns an exploratory Rust `SignalStudyInput` using only 128 sessions closed strictly before the decision and SPY as the benchmark. Use contemporaneous sectors. Revised bars alone cannot establish a point-in-time replay. Historical issuer mappings, corporate actions, receipt and usability evidence, factors, events, spot quotes and archived option chains are still needed.

## Issuer evidence and session assignments

For a new copy of the full SIP snapshot with the delisting supplement, run these commands once. Downloads resume from the local evidence pages. The panel build refuses incomplete evidence and preserves existing output.

```sh
folder=data/sip-20261215
.venv/bin/python -m deepgreen.evidence "$folder" issuers
.venv/bin/python -m deepgreen.evidence "$folder" actions
.venv/bin/python -m deepgreen.point_in_time "$folder"
```

[Issuer coverage](data/sip-20261215/panel/coverage.csv) · [Split bounds](data/sip-20261215/panel/splits.json) · [Origin assignments](data/sip-20261215/panel/assignments.parquet) · [Hashes](data/sip-20261215/panel/manifest.json)

The [pinned replay](https://github.com/taltmann0818/DeepGreenAlgo/blob/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/src/research/backtest.rs) resolves issuers when `known_at <= at` and `effective_from <= at < effective_to`. We sample [Massive common-stock directories](https://massive.com/docs/rest/stocks/tickers/all-tickers) on the first session of each year. Use CIK for issuer and composite FIGI for security. Exclude missing IDs, ambiguous tickers and concurrent classes for the same issuer. The mapping interval runs from the following midnight ET until the next observation boundary. Annual sampling can miss IPOs, renames and reuse within a year. Funds, other instruments and unsupported symbols remain in raw history only.

The strict panel uses actual download and revision clocks. Today's historical downloads have **no contemporaneous receipt evidence** for past decisions. Strict mode consequently produces no historical examples from this snapshot. To run a confirmatory study, supply independently timestamped vintages including bars and issuer evidence, then verify every decision prefix. The optional reconstructed mode estimates availability at the next local midnight for directory dates and action processing dates, and one minute after close for bars. Its results are exploratory. Never infer eligibility or historical publication from a backdated directory alone.

The worker uses [Alpaca actions](https://docs.alpaca.markets/us/reference/corporateactions-1) and Massive delistings. The Rust entry guard blocks known splits, mergers, delistings and adjusted options from 24 hours before entry through the target exit, inclusive. Rust handles mid-hold mergers and delistings. Renames and removals invalidate stale identity in Python. Historical option adjustments require separate evidence. The extra training filter excludes broken contexts and withholds labels across actions or missing sessions. It never rescales the already split-adjusted bars. Action coverage varies by type and year.

| Stage | Train origins | Validation origins | Test origins |
| --- | --- | --- | --- |
| Pretraining | 2016-01-04 to 2018-12-21 | 2019-01-16 to 2019-12-23 | 2020-01-16 to 2020-12-23 |
| RL | 2021-01-19 to 2023-12-21 | 2024-01-17 to 2024-12-23 | 2025-01-17 to 2026-05-26 |

These proposed outer bounds use five purged and ten embargoed sessions. Warm-up and missing evidence reduce usable dates. The final 126 sessions, 2026-06-17 through 2026-12-15, remain sealed for every fold. Three expanding RL development folds end before 2024. The TFT and credit templates preserve their own validation lengths and gaps. Check actual source freshness before registration. Rust's internal 730/90/90 calendar-day folds and three-day embargo assess supplied predictions separately.

```python
from pathlib import Path
from deepgreen.splits import load, examples

folder = Path("data/sip-20261215")
panel, plan = load(folder, reconstructed=True)  # Demonstrations only
train = examples(folder, panel, plan, "rl_dev_1", "train", symbols=["AAPL", "MSFT"])
sample = next(train)
assert sample.bars.shape == (128, 5)
```

Use `matters={(issuer_id, at): matter_ids}` and `reserved` containing all held-out matter IDs for event studies. Delayed labels must arrive by the fit cutoff. Context may look back into earlier sessions. Validation decisions survive missing outcomes. Only set `release_test=True` after approval for a frozen outer test. The loader cannot release the last 126 sessions. Raw files remain local, so the lock is a workflow control rather than access control.

## Pinned replay and W&B

Use a local DeepGreenAlgo clone containing the pinned Git object, Rust 1.88+ and the trusted CPU ONNX Runtime from its build. The script exports the commit without switching the clone, compares the worker, compiles with Cargo.lock and copies the runtime from the clone's target/ort-cache when available. Keep the model configs, tokenizer, two local safetensors and frozen TFT in the production Models layout.

```sh
./scripts/build-rust.sh ~/RustRoverProjects/DeepGreenAlgo
binary=artifacts/rust/dc529b2818ca656d7f9eb5f88dfd3a44aa847e1b/DeepGreen
shasum -a 256 -c Models/baseline.sha256
.venv/bin/python -m deepgreen.smoke "$binary" --snapshot "$folder/snapshot"
.venv/bin/python -m deepgreen.track "$folder/snapshot" --online
```

The smoke check validates the models. The optional snapshot flag also sends five historical inputs ending in December 2019 through the local Rust generator without evaluating returns. A separate **fictional** example exercises the offline W&B SDK, 1,000 controls, a three-session hold and chronology verification. Never sync smoke runs as study results. The data audit verifies hashes and logs counts, query settings and the Parquet digest. Omit `--online` to keep that audit offline.

For an approved experiment, pass `dataset_sha256=manifest["files"]["ohlcv.parquet"]` in the config for [run_trial](Research/wandb_backtest.py) with the reviewed plan, fold and model hashes, costs, and a trainer callback. The callback logs training metrics. The worker verifies chronology and logs the two simulated ledgers and validation tables. Keep raw observations, keys, replay inputs and private notes local. The first milestone does not fit models or supply a historical options archive.

## Demonstration report

[Native W&B Report](https://forge.coreweave.com/wandb/taltmann0818-wake-forest-university/DeepGreen/reports/DeepGreen-demo---Three-session-stock-forecasts--VmlldzoxODQ1MDU5Nw==) · [Run 7w0f59q5](https://forge.coreweave.com/wandb/taltmann0818-wake-forest-university/DeepGreen/runs/7w0f59q5) · [PDF](Research/demo-ohlcv-linear-v1-validation-7w0f59q5.pdf)

The reporting demonstration fits a deterministic linear model and runs the actual Rust price comparison with reconstructed clocks. It flags only schema-checked demo observations for scoring. It supplies no verified events, option chains or simulated fills. Rust used adaptive windows. The 2019 replay is a validation exercise and does not spend a registered trial.

```sh
.venv/bin/python -m deepgreen.demo data/sip-20261215
```

For a fresh workspace, adding `--online` logs one demonstration run and creates the local bundle under `reports/demo-ohlcv-linear-v1`. The online command refuses to overwrite a prior bundle. Run `.venv/bin/python -m deepgreen.reporting` to publish its W&B Report. Rerunning the reporting command reads the saved URL and refreshes the local PDF without creating another report. The PDF is a static rendering of the verified report text and run metrics. The SDK report remains interactive. Adapt the study-specific interpretation and metrics before publishing other experiments. Follow [AGENTS.md](AGENTS.md) for registration and review.

## Local exploratory Tempus comparison

The [TFT design](Research/tft_architecture_rl_experiment.md) has a local, price-only implementation. It uses reconstructed clocks, revised SIP history and the supplied Tempus v3 graph. The design remains unregistered. This implementation cannot release the final 126 sessions, access the broker or publish to W&B. It does not simulate contracts.

From the repository root with the verified snapshot, panel, pinned Rust binary, CPU ONNX Runtime and v3 bundle in place, use the following commands for a fresh output directory. Preserve the existing [local protocol](reports/tempus-v1/exploratory/protocol.md) in that directory before starting. Existing inputs and run folders are protected against replacement.

```sh
.venv/bin/python -m pip install -r requirements-tft.txt
.venv/bin/python -m deepgreen.tft_data
.venv/bin/python -m deepgreen.tft_train 0 1 2 3 4
.venv/bin/python -m deepgreen.tft_verify rust 2 3 4
.venv/bin/python -m deepgreen.tft_train 6 5
.venv/bin/python -m deepgreen.tft_verify 6 5
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m deepgreen.tft_evaluate
.venv/bin/python -m deepgreen.tft_report
```

- The input reader selects 32 symbols by taking the lowest SHA-256 digests of UTF-8 tickers in the core list. Each decision needs a 128-session continuous history and a valid reconstructed issuer mapping. Price data ends at the last development label on January 31, 2019. SPY supplies the trailing 60-session beta and realized market return. The same 27-feature adapter feeds every arm. Sector is Unknown and event columns are zero.
- The authoritative control uses the frozen graph directly via the pinned Rust `--no-env --tft-run` command on each date. The `rust/` folder contains the prices and both conversions. The Python runtime predictions in the frozen arm folders are retained only to diagnose runtime drift. The original graph uses dynamic quantization. Do not batch unrelated dates together.
- T2 is a compact reconstruction with soft feature selection, an LSTM and shared-value attention. T3 adds causal convolutions and an ordered head. T4 adds ranking loss. T6 and T5 both start at each T4 checkpoint and freeze its widths. Run T6 first so T5 can match its actual update count. The candidate exports expect float32 input `x` of shape (batch, 33, 27) with encoder rows first. They return (batch, 3, 7) log returns relative to the last close. They are research adapters and cannot replace the deployed graph.
- Local files under [reports/tempus-v1/exploratory](reports/tempus-v1/exploratory) include the ledger, curves, model exports, daily comparisons and paired intervals. In `predictions.parquet`, seed 0 denotes a deterministic control. Columns h1_q02 through h3_q98 contain log returns. T0 uses the encoder log-price center and all other arms use the last close. The signed score is the within-date rank of the beta-neutralized median divided by forecast volatility. Factor controls omit sector and size. Matched-quintile spreads are retrospective diagnostics subject to outcome availability and a 5 bp turnover proxy.

### Full-core T2 follow-up

The [updated exploratory report](Research/tempus-v1-exploratory-local-053df3cc.pdf) compares the frozen Tempus v3 graph with three T2 seeds on the complete 164-symbol candidate list. The [original 32-symbol report](reports/tempus-v1/exploratory/original-32.pdf) is preserved separately. The same development dates were used to select T2, so this comparison cannot establish performance on a new period.

The [core164 directory](reports/tempus-v1/core164) holds its own protocol, ledger, inputs, coverage, checkpoints and results. The worker verifies the original pinned files and requires the local preflight hashes in reports/tempus-v1/offline-checks-053df3cc.json. To reproduce in a clean workspace with those hashes and the same core164/protocol.md, run the commands below after installing requirements-tft.txt. Existing run directories are protected. No test-release switch is available.

```sh
.venv/bin/python -m deepgreen.tft_core
.venv/bin/python -m deepgreen.tft_core_coverage
.venv/bin/python -m deepgreen.tft_verify core164
.venv/bin/python -m deepgreen.tft_evaluate --core164
.venv/bin/python -m deepgreen.tft_core_audit
.venv/bin/python -m deepgreen.tft_core_report
```

The report generator writes core164/core164.pdf for inspection. The baseline uses a fresh full-date Rust inference pass because cross-sectional batching affects the quantized graph. Each new T2 fit selects its earliest minimum validation pinball, stops after five consecutive epochs without improvement and runs at most 30 epochs. The audit reopens all saved checkpoints, recomputes validation loss and checks daily IC, direction and net spread against the local prediction table. Coverage counts use the first applicable exclusion on each ticker-date.

## KiT FP8 comparison and forecast plots

The [January 2026 design](Research/kit_h3.md) compares frozen KiT, Chronos-Bolt small and Kronos small on 20 reconstructed sessions. To reproduce in a clean workspace, install requirements-tft.txt, place the original KiT checkpoint at Models/KiT_step_market_284M.pt and keep the two safetensors, tokenizer, verified SIP panel and pinned DeepGreen binary in their original locations. The offline Rust build reads the pinned Git object from ~/RustRoverProjects/DeepGreenAlgo and needs cached Cargo dependencies.

```sh
git clone https://github.com/Luciferbobo/KiT.git artifacts/kit-source
git -C artifacts/kit-source checkout --detach 78c77f9bb44b7829162644966a2828c95c982d00
.venv/bin/python -m deepgreen.kit_export
bash scripts/build-kit-controls.sh
.venv/bin/python -m deepgreen.kit_study KiT Chronos Kronos
.venv/bin/python -m deepgreen.kit_replay
.venv/bin/python -m deepgreen.kit_overlay
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m deepgreen.kit_pdf --local
```

The [exporter](deepgreen/kit_export.py) writes a weight-only E4M3FN ONNX velocity model with FP32 computation. It refuses to overwrite an existing graph. Input z has shape [batch, context + 3, 5] and contains clean normalized history followed by three noisy target tokens. Supply t and the unpadded calendar and identity tensors listed in KEYS. The output is the three-token velocity. The [sampler](deepgreen/kit_study.py) performs the Euler updates and price reconstruction. The study uses US daily scales fitted before the evaluation. The local predictions file records these scales.

Use the [shared PDF charts](deepgreen/forecast_plot.py) and [aggregate W&B panels](deepgreen/kit_publish.py) when adapting reports. The local example shows historical candles, observed volume, future realized prices, each model's forecast path and available uncertainty. Keep single-name inputs and predictions local. For authorized aggregate publication run `WANDB_MODE=online .venv/bin/python -m deepgreen.kit_publish`, then `.venv/bin/python -m deepgreen.kit_pdf` after verified readback. Retain the evaluation directory and report ID for corrections.

The added Tempus comparison requires the corrected NextGen evaluation, its January aux2026 tensors and the v3 bundle. The chart worker verifies the stored model and forecast hashes, requires a unique exact match for each historical input and uses v3 raw prices. The original three-arm test stays fixed.
