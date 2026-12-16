"""Training-worker integration. DeepGreen never imports or executes this module."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def configure_wandb(env_file=None):
    """Read only the W&B settings from an explicitly selected file. No shell expansion."""
    if env_file is not None:
        from dotenv import dotenv_values
        values = dotenv_values(env_file, interpolate=False)
        for key in ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_PROJECT"):
            if values.get(key):
                os.environ.setdefault(key, values[key])
    if os.getenv("WANDB_MODE") != "offline" and not os.getenv("WANDB_API_KEY"):
        raise ValueError("Set WANDB_API_KEY in the worker environment or use offline mode")
    return {
        "entity": os.getenv("WANDB_ENTITY") or "taltmann0818-wake-forest-university",
        "project": os.getenv("WANDB_PROJECT") or "DeepGreen",
    }


def run_trial(binary, dataset, plan_file, proposal, config, fit_and_predict, *,
              report_dir, env_file=None):
    """Run one reviewed arm. Only the caller supplies executable code and config."""
    plan = json.loads(Path(plan_file).read_bytes())
    sha = hashlib.sha256(Path(proposal).read_bytes()).hexdigest()
    if plan.get("kind") != "experiment" or plan.get("proposal_sha256") != sha:
        raise ValueError("Review the current proposal again")
    cost = config["research_expense_cents"]
    if type(cost) is not int or cost < 0:
        raise ValueError("Research expense must be a nonnegative integer in cents")
    target = configure_wandb(env_file)
    directory = Path(report_dir)
    directory.mkdir(parents=True, exist_ok=True)
    import wandb
    run = wandb.init(
        entity=target["entity"], project=target["project"],
        group=config["study"], job_type="train-backtest", save_code=False,
        settings=wandb.Settings(disable_git=True, console="off"),
        config={**config, "proposal_sha256": sha},
    )
    try:
        predictions = fit_and_predict(run.config, run.log)
        report, digest = replay(binary, dataset, predictions, cost)
        path = directory / f"{run.id}-report.json"
        with path.open("x", encoding="utf-8") as out:
            json.dump(report, out, allow_nan=False)
        log_backtest(run, report, digest)
    except BaseException:
        run.finish(exit_code=1)
        raise
    run.finish()
    return path


def candidate_dataset(base, predictions):
    """Freeze a single model arm. Require complete, unique point-in-time coverage."""
    dataset = copy.deepcopy(base)
    scores = {}
    for row in predictions:
        key = (row["issuer_id"], row["at"])
        signal = row["option_signal"]
        if (not key[0] or key in scores or type(row["at"]) is not int
                or type(row["known_at"]) is not int or not 0 < row["known_at"] <= row["at"]
                or type(signal) not in (int, float) or not math.isfinite(signal)
                or not -1 <= signal <= 1):
            raise ValueError("Duplicate, invalid or future-dated candidate forecast")
        scores[key] = signal
    if not scores:
        raise ValueError("No candidate forecasts")
    for obs in dataset["decisions"]:
        key = (obs["issuer_id"], obs["at"])
        if key not in scores:
            raise ValueError("Missing candidate forecast or duplicate decision")
        signal = scores.pop(key)
        signals = obs.get("signals") or [None] * 6
        if len(signals) != 6:
            raise ValueError("Expected six signal families")
        obs["signals"] = [*signals[:5], signal]
        obs.setdefault("models", {})["candidate"] = signal
        # Require archived chains. A preselected contract or cached scenario
        # from the baseline could otherwise carry that model's edge forward.
        obs["option"] = None
    if scores:
        raise ValueError("Candidate forecasts outside the frozen universe")
    for quote in dataset.get("option_quotes", []):
        quote.pop("base_net", None)
        quote.pop("stress_net", None)
    return dataset


def replay(binary, base, predictions, research_expense_cents):
    """Return a full Rust report and a reproducible digest. No provider credentials."""
    dataset = candidate_dataset(base, predictions)
    payload = json.dumps(dataset, sort_keys=True, allow_nan=False).encode()
    env = {k: os.environ[k] for k in ("SystemRoot", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR")
           if k in os.environ}
    with tempfile.TemporaryDirectory() as temp:
        src, dst = Path(temp) / "study.json", Path(temp) / "report.json"
        src.write_bytes(payload)
        cmd = [str(Path(binary).resolve(strict=True)), "--no-env"]
        subprocess.run([*cmd, "--backtest-verify", src], env=env, check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run([*cmd, "--backtest", src, dst, "--cap-cents", "50000",
                        "--controls", "1000", "--hold-sessions", "3",
                        "--research-cost-cents", str(research_expense_cents)],
                       env=env, check=True, stdout=subprocess.DEVNULL)
        report = json.loads(dst.read_bytes())
    if report["chronology"]["passed"] is not True:
        raise ValueError("Replay chronology failed")
    return report, hashlib.sha256(payload).hexdigest()


def log_backtest(run, report, digest):
    """Log only named aggregate metrics, validation rows and simulated equity."""
    if report["chronology"]["passed"] is not True:
        raise ValueError("Refusing to report results with failed chronology")
    import wandb
    model = next(row for row in report["model_comparison"] if row["name"] == "Model: candidate")
    if not model["observations"]:
        raise ValueError("No verified candidate observations")
    wf = report["walk_forward"]
    metrics = {
        "backtest/chronology_verified": 1,
        "backtest/resolved_decisions": report["resolved_decisions"],
        "backtest/quarantined_events": report["quarantined_events"],
        "backtest/research_expense_cents": report["research_expense_cents"],
        "signal/mean_ic": model["mean_ic"],
        "signal/mean_spread_bps": model["mean_spread_bps"],
        "signal/ic_dates": model["ic_dates"],
        "signal/matched_outcomes": model["matched_outcomes"],
        "signal/coverage_pct": model["coverage_pct"],
        "composite/pooled_oos_ic": wf["pooled_oos_ic"],
        "composite/pooled_oos_spread_bps": wf["pooled_oos_spread_bps"],
        "composite/adaptive_windows": int(wf["adaptive_windows"]),
    }
    for side in ("capped", "uncapped"):
        ledger = report[side + "_ledger"]
        for metric in ("trade_count", "net_pnl_cents", "max_drawdown_pct", "win_rate"):
            metrics[f"{side}/{metric}"] = ledger[metric]
        metrics[f"{side}/combined_net_cents"] = report[f"combined_{side}_net_cents"]
        metrics[f"{side}/pooled_oos_net_cents"] = wf[f"pooled_oos_{side}_net_cents"]
        metrics[f"{side}/p_value"] = report["random_controls"][side + "_p_value"]
        concentration = report["concentration_" + side]
        metrics[f"{side}/top1_issuer_share_pct"] = concentration["top1_issuer_share_pct"]
        metrics[f"{side}/ex_top5_net_cents"] = concentration[f"ex_top5_{side}_net_cents"]
    run.summary["replay_sha256"] = digest
    run.log({k: v for k, v in metrics.items() if v is not None})

    def table(rows, columns):
        return wandb.Table(columns=columns, data=[[row[c] for c in columns] for row in rows])

    tables = {
        "folds": table(wf["folds"], ["fold", "test_start", "test_end", "test_obs",
                                     "test_mean_ic", "test_mean_spread_bps",
                                     "test_capped_net_cents", "test_uncapped_net_cents"]),
        "bootstrap": table(report["bootstrap"], ["metric", "mean", "p02_5", "p97_5",
                                                "ci95_includes_zero"]),
        "sensitivity": table(report["sensitivity"], ["label", "delay_secs", "spread_multiplier",
                                                     "capped_net_cents", "uncapped_net_cents",
                                                     "capped_fills", "uncapped_fills"]),
    }
    for side in ("capped", "uncapped"):
        ledger = report[side + "_ledger"]
        tables[side + "_equity"] = table(ledger["equity_curve"], ["at", "equity_cents"])
        rejects = ledger["funnel"]["rejections_by_reason"]
        tables[side + "_rejections"] = wandb.Table(
            columns=["reason", "count"], data=[[k, v] for k, v in sorted(rejects.items())])
    run.log({"backtest/" + k: v for k, v in tables.items()})
