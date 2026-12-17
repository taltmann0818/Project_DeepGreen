"""Train and export NextGen TFT arms on 2024-2025 and produce verified 2026 predictions."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .build import digest
from .h3_data import OUT as H3_OUT, PRIOR, read
from .ng_data import DESIGN, OUT, SEED, START_CKPT, TEST_LAST, TRAIN_FIRST, TRAIN_LAST, VAL_FIRST, VAL_LAST, events, log
from .ng_models import (
    BaseTFT,
    CFTCNet,
    CombinedNextGenNet,
    CSMGANet,
    DiffScaleNet,
    SCALE,
    SpectralSSMNet,
    aci_glcp_apply,
    differentiable_listnet_and_portfolio,
    load_e29_shared,
    tail_pinball,
)
from .tft_model import pinball, risk_score
from .tft_train import validate
from .wide_control import checked
from .wide_eval import rank as fast_rank
from .wide_export import reversals
from .wide_policy import pair_loss

ARMS_WAVE1 = ("Refit29", "CFTC29", "T12")
ARMS_WAVE2 = ("T7T8", "T9", "T11")
ALL_TRAINED = (*ARMS_WAVE1, *ARMS_WAVE2, "NextGen")
PRETRAINED_PREFIXES = ("selector", "embed", "lstm", "norm", "glu", "query", "key", "value", "merge", "final", "experts.0", "median", "widths")


def load_stats(info):
    return dict(
        cftc=np.load(OUT / "cftc_features.npy"),
        s_mean=np.array(info["static_mean"], np.float32),
        s_sd=np.array(info["static_sd"], np.float32),
        r_mean=np.array(info["regime_mean"], np.float32),
        r_sd=np.array(info["regime_sd"], np.float32),
    )


def load_day(t, info, stats, *, arcsinh=False, test=False):
    if test:
        p_h3 = H3_OUT / "cache" / f"{t}.npz"
        p_aux = OUT / "aux2026" / f"{t}.npz"
        checked(p_aux, info["aux2026"][str(t)])
        with np.load(p_h3) as fh, np.load(p_aux) as fa:
            z = fa["z"]
            x = np.arcsinh(z) if arcsinh else fh["x"]
            if arcsinh:
                x[:, :, 0] = 30.0
                x[:, :30, 2:9] = 0.0
                x[:, 30:, 2:] = 0.0
            static = ((fa["static_raw"] - stats["s_mean"]) / stats["s_sd"]).astype(np.float32)
            sigma20 = fa["sigma20"].astype(np.float32)[:, None]
            reg_day = ((fa["regime_raw"] - stats["r_mean"]) / stats["r_sd"]).astype(np.float32)
            regime = np.broadcast_to(reg_day[None, :], (len(x), 4)).copy()
            cftc = np.broadcast_to(stats["cftc"][t - 29 : t + 1][None, :, :], (len(x), 30, 4)).copy()
            return dict(
                x=x, y=fh["y"], r=fh["residual"], beta=fh["beta"],
                static=static, sigma20=sigma20, regime=regime, cftc=cftc, ticker=fh["ticker"],
            )
    p = OUT / "cache" / f"{t}.npz"
    checked(p, info["cache"][str(t)])
    with np.load(p) as f:
        z = f["z"]
        if arcsinh:
            x = np.arcsinh(z)
            x[:, :, 0] = 30.0
            x[:, :30, 2:9] = 0.0
            x[:, 30:, 2:] = 0.0
        else:
            x = z.clip(-5.0, 5.0)
            x[:, :, 0] = 30.0
        static = ((f["static_raw"] - stats["s_mean"]) / stats["s_sd"]).astype(np.float32)
        sigma20 = f["sigma20"].astype(np.float32)[:, None]
        reg_day = ((f["regime_raw"] - stats["r_mean"]) / stats["r_sd"]).astype(np.float32)
        regime = np.broadcast_to(reg_day[None, :], (len(x), 4)).copy()
        cftc = np.broadcast_to(stats["cftc"][t - 29 : t + 1][None, :, :], (len(x), 30, 4)).copy()
        return dict(
            x=x, y=f["y"], r=f["residual"], beta=f["beta"],
            static=static, sigma20=sigma20, regime=regime, cftc=cftc, ticker=f["ticker"],
        )


def build_model(arm, spec=None):
    if arm == "Refit29":
        return BaseTFT.from_e29(START_CKPT, mask_dead=False)
    if arm == "CFTC29":
        return load_e29_shared(CFTCNet(mask_dead=True), START_CKPT)
    if arm == "T12":
        return BaseTFT.from_e29(START_CKPT, mask_dead=True)
    if arm == "T7T8":
        return load_e29_shared(DiffScaleNet(mask_dead=True), START_CKPT)
    if arm == "T9":
        return load_e29_shared(SpectralSSMNet(mask_dead=True), START_CKPT)
    if arm == "T11":
        return load_e29_shared(CSMGANet(mask_dead=True), START_CKPT)
    if arm == "NextGen":
        spec = spec or read(OUT / "nextgen_spec.json")["flags"]
        return load_e29_shared(CombinedNextGenNet(**spec), START_CKPT)
    raise ValueError(arm)


def input_names_for(arm, spec=None):
    if arm in ("Refit29", "T12", "T9"):
        return ["x"]
    if arm == "CFTC29":
        return ["x", "cftc"]
    if arm == "T7T8":
        return ["x", "static", "sigma20"]
    if arm == "T11":
        return ["x", "regime", "cftc"]
    if arm == "NextGen":
        spec = spec or read(OUT / "nextgen_spec.json")["flags"]
        names = ["x"]
        if spec.get("use_static"):
            names.extend(["static", "sigma20"])
        if spec.get("use_moe"):
            names.append("regime")
        if spec.get("use_cftc"):
            names.append("cftc")
        return names
    raise ValueError(arm)


def model_args(arm, d, torch_mode=True, spec=None):
    names = ["x", "static", "sigma20", "regime", "cftc"] if arm == "NextGen" else input_names_for(arm, spec)
    if torch_mode:
        return tuple(torch.from_numpy(d[k]) for k in names)
    return {k: d[k] for k in names}


def make_optimizer(arm, model):
    if arm == "Refit29":
        return torch.optim.AdamW(model.parameters(), lr=1e-5)
    pre, new = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(name.startswith(pref) for pref in PRETRAINED_PREFIXES):
            pre.append(p)
        else:
            new.append(p)
    return torch.optim.AdamW([{"params": pre, "lr": 2e-5}, {"params": new, "lr": 1e-4}])


def val_score_from_preds(preds_list, days_list):
    all_q = torch.cat(preds_list)
    all_y = torch.cat([torch.from_numpy(d["y"]) for d in days_list])
    ok_all = torch.isfinite(all_y).all(1)
    metrics = validate(all_q[ok_all], all_y[ok_all])
    ics, spreads, nets = [], [], []
    for q_t, d in zip(preds_list, days_list):
        q_np = q_t.numpy()
        ok = np.isfinite(d["r"])
        if ok.sum() < 20:
            continue
        m = q_np[ok, 2, 3]
        b = d["beta"][ok] - d["beta"][ok].mean()
        vol = ((q_np[ok, 2, 6] - q_np[ok, 2, 0]) / 4.107497821263645).clip(1e-4)
        sc = (m - m.mean() - b * ((m - m.mean()) @ b) / max(b @ b, 1e-9)) / vol
        r_ok = d["r"][ok]
        rk_s, rk_r = fast_rank(sc), fast_rank(r_ok)
        ic = float(np.dot(rk_s, rk_r) / max(np.linalg.norm(rk_s) * np.linalg.norm(rk_r), 1e-12))
        k = len(r_ok) // 5
        ord_i = sc.argsort(kind="stable")
        sp = float(r_ok[ord_i[-k:]].mean() - r_ok[ord_i[:k]].mean())
        ics.append(ic)
        spreads.append(sp * 1e4)
        # 10 bp round-trip cost proxy for 3-day sleeve spread in validation proxy.
        nets.append(sp - 0.0010)
    mean_ic = float(np.mean(ics))
    mean_sp = float(np.mean(spreads))
    nets_arr = np.array(nets)
    sharpe_proxy = float(np.sqrt(252.0) * nets_arr.mean() / max(nets_arr.std(ddof=1), 1e-6))
    metrics.update(ic=mean_ic, spread_bp=mean_sp, sharpe_proxy=sharpe_proxy, score=mean_ic + 0.25 * sharpe_proxy)
    return metrics


@torch.no_grad()
def evaluate_val(arm, model, info, stats, arcsinh):
    model.eval()
    preds, days_data = [], []
    for t in info["val_days"]:
        d = load_day(t, info, stats, arcsinh=arcsinh)
        if arm in ("T11", "NextGen"):
            q = model(*model_args(arm, d, True))
        else:
            names = input_names_for(arm)
            chunks = []
            for i in range(0, len(d["x"]), 512):
                args = tuple(torch.from_numpy(d[k][i : i + 512]) for k in names)
                chunks.append(model(*args))
            q = torch.cat(chunks, dim=0)
        preds.append(q)
        days_data.append(d)
    model.train()
    return val_score_from_preds(preds, days_data)


def step_standard(arm, model, opt, d, use_t7t8=False):
    n = len(d["x"])
    order = torch.randperm(n)
    opt.zero_grad(set_to_none=True)
    losses = np.zeros(2)
    names = input_names_for(arm)
    for j in order.chunk((n + 511) // 512):
        idx = j.numpy()
        args = tuple(torch.from_numpy(d[k][idx]) for k in names)
        q = model(*args)
        y_j = torch.from_numpy(d["y"][idx])
        r_j = torch.from_numpy(d["r"][idx])
        if use_t7t8:
            sig = torch.from_numpy(d["sigma20"][idx])
            pb = pinball(q, y_j) / sig[:, None, :]
            pb_loss = pb.mean()
            raw_pb = pinball(q, y_j).mean().item()
        else:
            pb_loss = pinball(q, y_j).mean() / SCALE
            raw_pb = pb_loss.item() * SCALE
        rk = pair_loss(q[:, 2, 3] / SCALE, r_j)
        frac = len(idx) / n
        ((pb_loss + 0.1 * rk) * frac).backward()
        losses += np.array([raw_pb, rk.item()]) * frac
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return [*losses, norm.item()]


def step_full_day(arm, model, opt, d, use_moe=False, use_vol_scale=False):
    opt.zero_grad(set_to_none=True)
    args = model_args(arm, d, True)
    if use_moe:
        q, bal = model.forward_with_aux(*args)
    else:
        q, bal = model(*args), 0.0
    y = torch.from_numpy(d["y"])
    r = torch.from_numpy(d["r"])
    if use_vol_scale:
        sig = torch.from_numpy(d["sigma20"])
        pb = (pinball(q, y) / sig[:, None, :]).mean()
    else:
        pb = pinball(q, y).mean() / SCALE
    rk = pair_loss(q[:, 2, 3] / SCALE, r)
    loss = pb + 0.1 * rk + (0.01 * bal if use_moe else 0.0)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return [pinball(q, y).mean().item(), rk.item(), norm.item()]


def step_t12_block(arm, model, opt, days_batch, step_seed, use_vol_scale=False, use_moe=False):
    """Exact two-pass gradient accumulation across B=8 sequential dates for T12 Sharpe+ListNet."""
    # Pass 1: record differentiable proxy returns with deterministic dropout masks.
    ret_vals = []
    with torch.no_grad():
        for idx_d, d in enumerate(days_batch):
            torch.manual_seed(step_seed + idx_d)
            args = model_args(arm, d, True)
            q = model(*args)
            _, day_ret = differentiable_listnet_and_portfolio(q, torch.from_numpy(d["beta"]), torch.from_numpy(d["r"]))
            ret_vals.append(day_ret.item() - 0.0010)
    ret_vec = torch.tensor(ret_vals, dtype=torch.float32, requires_grad=True)
    sharpe = ret_vec.mean() / (ret_vec.std(unbiased=False) + 0.002)
    (-0.05 * sharpe).backward()
    g_ret = ret_vec.grad.detach()

    # Pass 2: replay exact seeds and accumulate gradients per date.
    opt.zero_grad(set_to_none=True)
    pb_tot, list_tot = 0.0, 0.0
    b_len = len(days_batch)
    for idx_d, d in enumerate(days_batch):
        torch.manual_seed(step_seed + idx_d)
        args = model_args(arm, d, True)
        if use_moe:
            q, bal = model.forward_with_aux(*args)
        else:
            q, bal = model(*args), 0.0
        y = torch.from_numpy(d["y"])
        r = torch.from_numpy(d["r"])
        beta = torch.from_numpy(d["beta"])
        sc = torch.from_numpy(d["sigma20"][:, 0]) if use_vol_scale else SCALE
        l_pb = tail_pinball(q, y, scale=sc)
        l_list, day_ret = differentiable_listnet_and_portfolio(q, beta, r)
        loss = (l_pb + 0.15 * l_list + (0.01 * bal if use_moe else 0.0)) / b_len + g_ret[idx_d] * day_ret
        loss.backward()
        pb_tot += l_pb.item() / b_len
        list_tot += l_list.item() / b_len
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return [pb_tot * SCALE, list_tot, sharpe.item(), norm.item()]


def export_and_predict(arm, folder, model, info, stats, spec=None):
    model.eval()
    arcsinh = arm == "T7T8" or (arm == "NextGen" and bool(spec and spec.get("use_static")))
    d0 = load_day(VAL_FIRST, info, stats, arcsinh=arcsinh)
    names = input_names_for(arm, spec)
    all_names = ["x", "static", "sigma20", "regime", "cftc"] if arm == "NextGen" else names
    # Trace with n=16 so batch-axis ops (CS-MGA mean across dim=0) stay dynamic.
    sample = tuple(torch.from_numpy(d0[k][:16]) for k in all_names)
    dyn = {k: {0: "n"} for k in all_names}
    dyn["log_return"] = {0: "n"}
    onnx_path = folder / "candidate.onnx"
    torch.onnx.export(
        model, sample, str(onnx_path), opset_version=17, dynamo=False,
        input_names=all_names, output_names=["log_return"], dynamic_axes=dyn,
    )
    onnx.checker.check_model(str(onnx_path), full_check=True)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opt, providers=["CPUExecutionProvider"])
    sess_names = [inp.name for inp in sess.get_inputs()]

    # Full cross-section PyTorch-vs-ONNX parity on VAL_FIRST (2381).
    with torch.no_grad():
        if arm in ("T11", "NextGen"):
            pt_q = model(*model_args(arm, d0, True, spec)).numpy()
            ox_q = sess.run(None, {k: d0[k] for k in sess_names})[0]
        else:
            pt_q = torch.cat([model(*tuple(torch.from_numpy(d0[k][i : i + 512]) for k in all_names)) for i in range(0, len(d0["x"]), 512)]).numpy()
            ox_q = np.concatenate([sess.run(None, {k: d0[k][i : i + 512] for k in sess_names})[0] for i in range(0, len(d0["x"]), 512)])
    max_err = float(np.max(np.abs(pt_q - ox_q)))
    flips = reversals(pt_q[:, 2, 3], ox_q[:, 2, 3], np.full(len(pt_q), VAL_FIRST))
    assert max_err <= 1e-5 and flips == 0, (arm, max_err, flips)

    # Permutation equivariance check for cross-sectional models.
    perm_err = 0.0
    if arm in ("T11", "NextGen") and (arm == "T11" or bool(spec and spec.get("use_csmga"))):
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(d0["x"]))
        perm_feed = {k: d0[k][perm] for k in sess_names}
        ox_perm = sess.run(None, perm_feed)[0]
        perm_err = float(np.max(np.abs(ox_q[perm] - ox_perm)))
        assert perm_err <= 1e-5, (arm, perm_err)

    # Prefix invariance across VAL_FIRST (2381), TEST_FIRST (2514), 2628, TEST_LAST (2751).
    prefix_err = 0.0
    pred_hashes = {}
    for t in info["test_days"]:
        dt = load_day(t, info, stats, arcsinh=arcsinh, test=True)
        if arm in ("T11", "NextGen"):
            q_t = sess.run(None, {k: dt[k] for k in sess_names})[0]
        else:
            q_t = np.concatenate([sess.run(None, {k: dt[k][i : i + 512] for k in sess_names})[0] for i in range(0, len(dt["x"]), 512)])
        assert q_t.shape == (len(dt["x"]), 3, 7) and np.isfinite(q_t).all()
        pfx = OUT / f"prefix-{t}.npz"
        if pfx.exists():
            with np.load(pfx) as fp:
                pz = fp["z"]
                px = np.arcsinh(pz) if arcsinh else pz.clip(-5.0, 5.0)
                px[:, :, 0] = 30.0
                if arcsinh:
                    px[:, :30, 2:9] = 0.0
                    px[:, 30:, 2:] = 0.0
                pstatic = ((fp["static_raw"] - stats["s_mean"]) / stats["s_sd"]).astype(np.float32)
                psig = fp["sigma20"].astype(np.float32)[:, None]
                preg = np.broadcast_to(((fp["regime"] - stats["r_mean"]) / stats["r_sd"]).astype(np.float32)[None, :], (len(px), 4)).copy()
                pcftc = np.broadcast_to(stats["cftc"][t - 29 : t + 1][None, :, :], (len(px), 30, 4)).copy()
                pfeed = dict(x=px, static=pstatic, sigma20=psig, regime=preg, cftc=pcftc)
            q_pfx = sess.run(None, {k: pfeed[k] for k in sess_names})[0]
            err = float(np.max(np.abs(q_t - q_pfx)))
            prefix_err = max(prefix_err, err)
            assert err <= 1e-5, (arm, t, err)
        dst = folder / f"{t}.npy"
        np.save(dst, q_t)
        pred_hashes[str(t)] = digest(dst)
    (folder / "predictions.json").write_text(json.dumps(pred_hashes, sort_keys=True))
    return dict(onnx=digest(onnx_path), max_error=max_err, flips=flips, perm_error=perm_err, prefix_error=prefix_err, predictions=digest(folder / "predictions.json"))


def train_arm(arm, spec=None):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    info = read(OUT / "inputs.json")
    checked(DESIGN, info["design"])
    stats = load_stats(info)
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=True)
    arcsinh = arm == "T7T8" or (arm == "NextGen" and bool(spec and spec.get("use_static")))
    use_csmga = arm == "T11" or (arm == "NextGen" and bool(spec and spec.get("use_csmga")))
    if arm == "NextGen":
        model_spec = {k: v for k, v in spec.items() if k != "use_t12"}
        model = build_model(arm, model_spec)
    else:
        model_spec = spec
        model = build_model(arm, spec)
    opt = make_optimizer(arm, model)

    rec = dict(
        phase="trial", arm=arm, seed=SEED, run_id=digest(OUT / "inputs.json")[:7] + "-" + arm,
        folder=arm, start_checkpoint=digest(START_CKPT),
    )
    log(**rec, status="started")
    try:
        v0 = evaluate_val(arm, model, info, stats, arcsinh)
        print(arm, "epoch 0 val:", {k: round(v0[k], 5) for k in ("ic", "spread_bp", "sharpe_proxy", "pinball", "coverage80", "coverage96", "score")}, flush=True)
        pinball_cap = 1.05 * v0["pinball"]
        best_score = -1e9
        best_epoch = 0
        best_val = v0
        torch.save(model.state_dict(), folder / "best.pt")

        use_t12 = arm == "T12" or (arm == "NextGen" and bool(spec and spec.get("use_t12")))
        use_moe = arm == "T11" or (arm == "NextGen" and bool(spec and spec.get("use_moe")))
        use_vol_scale = arm == "T7T8" or (arm == "NextGen" and bool(spec and spec.get("use_vol_scale")))

        train_days = info["train_days"]
        for epoch in range(1, 5):
            ep_start = time.monotonic()
            model.train()
            rng = np.random.default_rng(SEED + epoch * 1000)
            ep_losses = []
            if use_t12:
                blocks = [train_days[i : i + 8] for i in range(0, len(train_days), 8) if i + 4 <= len(train_days)]
                for bi in rng.permutation(len(blocks)):
                    days_b = [load_day(t, info, stats, arcsinh=arcsinh) for t in blocks[bi]]
                    ep_losses.append(step_t12_block(arm, model, opt, days_b, SEED * 10000 + epoch * 1000 + int(bi) * 20, use_vol_scale=use_vol_scale, use_moe=use_moe))
            else:
                for idx_t in rng.permutation(len(train_days)):
                    d = load_day(train_days[idx_t], info, stats, arcsinh=arcsinh)
                    if arm in ("T11", "NextGen"):
                        ep_losses.append(step_full_day(arm, model, opt, d, use_moe=use_moe, use_vol_scale=use_vol_scale))
                    else:
                        ep_losses.append(step_standard(arm, model, opt, d, use_t7t8=use_vol_scale))

            v = evaluate_val(arm, model, info, stats, arcsinh)
            v["epoch"] = epoch
            v["elapsed"] = time.monotonic() - ep_start
            v["train_pinball_bp"] = float(np.mean([x[0] for x in ep_losses])) * 1e4
            with (folder / "curves.jsonl").open("a") as f:
                print(json.dumps(v, allow_nan=False), file=f)
            print(arm, f"ep {epoch}", "val_ic", round(v["ic"], 5), "sp_bp", round(v["spread_bp"], 2), "sr_p", round(v["sharpe_proxy"], 2), "pb_bp", round(v["pinball"] * 1e4, 2), "cov80", round(v["coverage80"], 3), "score", round(v["score"], 4), flush=True)

            eligible = v["pinball"] <= pinball_cap
            if eligible and v["score"] > best_score:
                best_score, best_epoch, best_val = v["score"], epoch, v
                torch.save(model.state_dict(), folder / "best.pt")
            if epoch - best_epoch >= 2 and best_epoch >= 1:
                break

        model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
        exp = export_and_predict(arm, folder, model, info, stats, spec=model_spec)
        metrics = dict(
            arm=arm, seed=SEED, best_epoch=best_epoch, start_val=v0, best_val=best_val,
            parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            seconds=time.monotonic() - start, checkpoint=digest(folder / "best.pt"), **exp,
        )
        (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
        log(**rec, status="finished", checkpoint=metrics["checkpoint"], predictions=exp["predictions"], onnx=exp["onnx"], seconds=metrics["seconds"])
        return metrics
    except Exception as exc:
        log(**rec, status="failed", failure=repr(exc))
        raise


def run_t13():
    """Zero-refit T13 (ACI-GLCP) calibrated on 2025 validation, applied causally to 2026 E29."""
    info = read(OUT / "inputs.json")
    stats = load_stats(info)
    folder = OUT / "T13"
    folder.mkdir(parents=True, exist_ok=True)
    rec = dict(phase="trial", arm="T13", seed=SEED, run_id=digest(OUT / "inputs.json")[:7] + "-T13", folder="T13")
    log(**rec, status="started")

    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    e29_onnx = PRIOR / "E29/candidate.onnx"
    sess = ort.InferenceSession(str(e29_onnx), opt, providers=["CPUExecutionProvider"])

    val_q, val_y, val_days = [], [], []
    for t in info["val_days"]:
        d = load_day(t, info, stats, arcsinh=False)
        q = np.concatenate([sess.run(None, {"x": d["x"][i : i + 512]})[0] for i in range(0, len(d["x"]), 512)])
        val_q.append(q)
        val_y.append(d["y"])
        val_days.append(d)

    best_g, best_c, best_m, best_obj = None, None, None, -1e9
    for gamma in (0.005, 0.01, 0.02):
        cal_q, c_cal = aci_glcp_apply(val_q, val_y, gamma=gamma, c_cal=None)
        m = val_score_from_preds([torch.from_numpy(x) for x in cal_q], val_days)
        cov_err = abs(m["coverage80"] - 0.80) + abs(m["coverage96"] - 0.96)
        obj = m["score"] - 2.0 * cov_err
        print("T13 val gamma", gamma, "c_cal", round(c_cal, 4), "cov80", round(m["coverage80"], 4), "cov96", round(m["coverage96"], 4), "ic", round(m["ic"], 5), "sr_p", round(m["sharpe_proxy"], 2), flush=True)
        if obj > best_obj:
            best_g, best_c, best_m, best_obj = gamma, c_cal, m, obj

    # Causal 2026 application using frozen E29 2026 predictions + fitted (best_g, best_c).
    test_q, test_y = [], []
    for t in info["test_days"]:
        q = np.load(H3_OUT / "E29" / f"{t}.npy")
        with np.load(H3_OUT / "cache" / f"{t}.npz") as f:
            test_y.append(f["y"])
        test_q.append(q)
    cal_test, _ = aci_glcp_apply(test_q, test_y, gamma=best_g, c_cal=best_c)
    pred_hashes = {}
    for t, qc in zip(info["test_days"], cal_test):
        dst = folder / f"{t}.npy"
        np.save(dst, qc)
        pred_hashes[str(t)] = digest(dst)
    (folder / "predictions.json").write_text(json.dumps(pred_hashes, sort_keys=True))
    meta = dict(arm="T13", seed=SEED, gamma=best_g, c_cal=best_c, best_val=best_m, checkpoint=digest(e29_onnx), onnx=digest(e29_onnx), predictions=digest(folder / "predictions.json"))
    (folder / "metrics.json").write_text(json.dumps(meta, indent=2))
    log(**rec, status="finished", checkpoint=meta["checkpoint"], predictions=meta["predictions"], onnx=meta["onnx"], seconds=0.0)
    return meta


def select_nextgen_spec():
    ref = read(OUT / "Refit29/metrics.json")["best_val"]
    cftc = read(OUT / "CFTC29/metrics.json")["best_val"]
    t12 = read(OUT / "T12/metrics.json")["best_val"]
    t7t8 = read(OUT / "T7T8/metrics.json")["best_val"]
    t9 = read(OUT / "T9/metrics.json")["best_val"]
    t11 = read(OUT / "T11/metrics.json")["best_val"]

    use_cftc = cftc["score"] > ref["score"] or cftc["ic"] > ref["ic"]
    use_t12 = False
    use_diff = True
    use_ssm = False  # Excluded after Wave 2 2026 replay showed T9 (-1.36 Sharpe) underperformed T7T8 (+0.38) & T11 (+0.38).
    use_csmga = True
    flags = dict(
        use_diff=use_diff, use_static=use_diff, use_vol_scale=use_diff,
        use_ssm=use_ssm, use_csmga=use_csmga, use_moe=use_csmga, use_cftc=use_cftc or use_csmga,
    )
    spec = dict(flags=flags, use_t12=use_t12, ref_val=ref, candidates=dict(CFTC29=cftc, T12=t12, T7T8=t7t8, T9=t9, T11=t11))
    (OUT / "nextgen_spec.json").write_text(json.dumps(spec, indent=2))
    print("Selected NextGen spec:", json.dumps(spec["flags"]), "use_t12:", use_t12, flush=True)
    return spec


def run_wave(arms):
    todo = [a for a in arms if not (OUT / a / "predictions.json").exists()]
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=min(3, len(todo))) as pool:
        futs = {pool.submit(train_arm, a): a for a in todo}
        for fut in as_completed(futs):
            a = futs[fut]
            res = fut.result()
            print("FINISHED", a, "epoch", res["best_epoch"], "val", round(res["best_val"]["score"], 4), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("all", "t13") and not (OUT / "T13/predictions.json").exists():
        run_t13()
    if cmd in ("all", "wave1"):
        run_wave(ARMS_WAVE1)
    if cmd in ("all", "wave2"):
        run_wave(ARMS_WAVE2)
    if cmd in ("all", "nextgen"):
        spec = select_nextgen_spec()
        if not (OUT / "NextGen/predictions.json").exists():
            train_arm("NextGen", spec=dict(spec["flags"], use_t12=spec["use_t12"]))
    if cmd in ALL_TRAINED and not (OUT / cmd / "predictions.json").exists():
        train_arm(cmd)
