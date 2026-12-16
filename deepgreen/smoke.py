"""Offline end-to-end check of the supplied worker and the production Rust CLI."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from Research.wandb_backtest import run_trial


def check_inputs(cmd, models, snapshot, folder):
    """Test the production input contract on an early cross-section without labels."""
    from .dataset import study, verify

    verify(snapshot)
    sectors = {"AAPL": "Technology", "MSFT": "Technology", "JPM": "Financial",
               "GOOGL": "Communication", "AMZN": "Consumer_Discretionary"}
    # 2019-12-31 22:00 UTC. No return targets, account state, or archived chains.
    payload = study(snapshot, decision_at=1577829600, sectors=sectors)
    src, dst = folder / "input.json", folder / "signals.json"
    src.write_text(json.dumps(payload, allow_nan=False))
    subprocess.run([*cmd, "--generate-signals", src, dst, models], env={}, check=True)
    output = json.loads(dst.read_bytes())
    if set(sectors) != {row["ticker"] for row in output["details"]}:
        raise ValueError("Incomplete model output")
    for row in output["details"]:
        for model in ("tft", "kronos", "chronos"):
            if row[f"{model}_r_hat_h"] is None:
                raise ValueError(f"Missing {model} prediction")
    print("All three model outputs present for the historical input fixture.")


def smoke(binary, models, snapshot=None):
    binary = str(binary.resolve(strict=True))
    cmd = [binary, "--no-env"]
    checked = json.loads(subprocess.check_output([*cmd, "--models-check", models], env={}))
    for field in ("chronos_bolt_small_loaded", "kronos_small_loaded", "tft_onnx_verified",
                  "tft_graph_checked"):
        if not checked[field]:
            raise RuntimeError(f"Rust models check failed on {field}")
    os.environ["WANDB_MODE"] = "offline"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if snapshot:
            check_inputs(cmd, models, snapshot, folder)
        study = folder / "fictional.json"
        subprocess.run([*cmd, "--backtest-example", study], env={}, check=True)
        dataset = json.loads(study.read_bytes())

        def fixture(config, log):
            log({"smoke/fixture_decisions": len(dataset["decisions"])})
            return [dict(issuer_id=d["issuer_id"], at=d["at"], known_at=d["at"],
                         option_signal=d["signals"][5]) for d in dataset["decisions"]]

        proposal = folder / "fixture.md"
        proposal.write_text("Fictional test of the offline worker. No model fitting.")
        # This temporary fixture only tests the worker interface. Never use it for a trial.
        plan = folder / "fixture.json"
        plan.write_text(json.dumps(dict(kind="experiment",
                                        proposal_sha256=hashlib.sha256(proposal.read_bytes()).hexdigest())))
        report = run_trial(binary, dataset, plan, proposal,
                           dict(study="offline-fictional-smoke", research_expense_cents=0),
                           fixture, report_dir="reports/smoke")
        print("Fictional replay passed chronology checks.", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--models", type=Path, default=Path("Models"))
    parser.add_argument("--snapshot", type=Path, help="Also exercise the December 2019 SIP input fixture")
    args = parser.parse_args()
    smoke(args.binary, args.models, args.snapshot)
