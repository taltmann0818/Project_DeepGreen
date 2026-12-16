"""Serial local-only development runs. No W&B, broker or test-release flag."""
import json
import time
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch

from .build import digest
from .tft_data import OUT, ROOT, FOLDS
from .tft_model import TFT, pinball, pair_loss
from .tft_post import continuation

SEEDS = (17, 29, 43)
ARMS = [(a, 0) for a in (0, 1)]+[(a, seed) for a in (2, 3, 4, 6, 5) for seed in SEEDS]


def data(out=OUT):
    meta = json.loads((out/"data.json").read_text())
    for path, sha in meta["files"].items():
        p = Path(path)
        if out == OUT and p.name == "tft_data.py" and p.is_absolute():
            # The original 32-symbol run froze its reader before the core extension.
            p = OUT/"original-tft-data.py"
        if digest(p) != sha:
            raise ValueError(f"Changed input: {path}")
    with np.load(out/"inputs.npz") as archive:
        d = dict(archive)
    if d["day"].max() > 771 or len(d["dates"]) != 775 or d["dates"][-1] != "2019-01-31":
        raise ValueError("Unexpected input range")
    return d


def split(d, fold):
    if fold not in FOLDS:
        raise ValueError("Development only")
    blocks = json.loads((ROOT/"panel/splits.json").read_bytes())["folds"][fold]["blocks"]
    parts = {}
    for role, b in blocks.items():
        ix = (d["day"] >= b["first"]) & (d["day"] <= b["last"])
        if role != "test":
            ix &= (d["known"] > d["at"][d["day"]]) & (d["known"] <= d["at"][b["stop"]-1])
        if role == "train":
            counts = np.bincount(d["day"][ix], minlength=len(d["dates"]))
            ix &= counts[d["day"]] >= 10
        parts[role] = np.flatnonzero(ix)
    assert d["known"][parts["train"]].max() < d["at"][d["day"][parts["validation"]].min()]
    assert d["known"][parts["validation"]].max() < d["at"][d["day"][parts["test"]].min()]
    return parts


def groups(d, ix):
    return np.split(ix, 1+np.flatnonzero(np.diff(d["day"][ix])))


def batches(g, seed, epoch):
    order = np.random.default_rng(seed+epoch*1000).permutation(len(g))
    for i in range(0, len(g), 8):
        a = [g[j] for j in order[i:i+8]]
        yield np.concatenate(a), list(map(len, a))


def validate(q, y):
    cover = (q <= y[:, :, None])
    return dict(pinball=pinball(q, y).mean().item(),
                direction=((q[:, 2, 3]*y[:, 2]>0)[y[:, 2]!=0]).float().mean().item(),
                coverage80=(cover[:, :, 1] & ~cover[:, :, 5]).float().mean().item(),
                coverage96=(cover[:, :, 0] & ~cover[:, :, 6]).float().mean().item())


def predict(model, x, ix):
    return torch.cat([model(x[j]) for j in np.array_split(ix, (len(ix)+255)//256)])


def objective(q, y, r, lengths, ranking):
    loss = pinball(q, y).mean()
    if ranking:
        loss = loss+.1*pair_loss(q[:, 2, 3], r, lengths)
    return loss


def update(model, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()


def fit(d, part, arm, seed, fold, folder, *, max_epochs=8):
    if not 1 <= max_epochs <= 30:
        raise ValueError("Expected an epoch cap from 1 to 30")
    torch.manual_seed(seed)
    tr, val, test = (part[k] for k in ("train", "validation", "test"))
    g = groups(d, tr)
    scale = float(d["y"][tr].std())
    x = torch.from_numpy(d["x"])
    y = torch.tensor(d["y"]/scale, dtype=torch.float32)
    r = torch.tensor(d["residual"], dtype=torch.float32)
    model = TFT(arm >= 3)
    if arm >= 5:
        return continuation(d, part, arm, seed, fold, folder, model, x, y, r, scale, g)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003)
    best = np.inf
    curves = []
    for epoch in range(1, max_epochs+1):
        model.train()
        losses = []
        for j, lengths in batches(g, seed, epoch):
            loss = objective(model(x[j]), y[j], r[j], lengths, arm == 4)
            update(model, opt, loss)
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            metrics = validate(predict(model, x, val)*scale, y[val]*scale)
        if not np.isfinite(metrics["pinball"]):
            raise ValueError("Nonfinite validation pinball")
        curves.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), **metrics))
        if metrics["pinball"] < best:
            best, selected = metrics["pinball"], epoch
            torch.save(model.state_dict(), folder/"best.pt")
        if max_epochs == 30:
            with (folder/"epochs.jsonl").open("a") as log:
                print(json.dumps(dict(**curves[-1], best_epoch=selected,
                                      utc=datetime.now(timezone.utc).isoformat()), allow_nan=False), file=log)
        if epoch-selected >= 5:
            break
    model.load_state_dict(torch.load(folder/"best.pt", weights_only=True))
    with torch.no_grad():
        start = time.perf_counter()
        q = predict(model, x, test)*scale
        latency = 1e6*(time.perf_counter()-start)/len(test)
        j = groups(d, test)[0]
        prefix = model(x[j])*scale
        gate = model.encode(x[j])[1]
    return q, dict(epoch=selected, curves=curves, scale=scale, max_epochs=max_epochs, patience=5,
                   stopped_early=len(curves)<max_epochs, parameters=sum(p.numel() for p in model.parameters()),
                   us_per_row=latency, gate_quantiles=None if gate is None else torch.quantile(
                       gate, torch.tensor([.05,.5,.95])).tolist(), prefix_error=prefix_check(q, prefix))


def prefix_check(q, prefix):
    err = (q[:len(prefix)]-prefix).abs().max().item()
    if not err <= 1e-5:
        raise ValueError("Prefix error")
    return err


def record(out=OUT, **fields):
    with (out/"ledger.jsonl").open("a") as fp:
        print(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), **fields), allow_nan=False), file=fp)


def run(d, arm, seed, fold, *, out=OUT, arms=ARMS, max_epochs=8, frozen=None):
    part = split(d, fold)
    test = part["test"]
    name = f"T{arm}-{seed or 'frozen'}"
    folder = out/name/fold
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {p.name:digest(p) for p in [out/"data.json", Path(__file__), Path("deepgreen/tft_model.py"),
                                        Path("deepgreen/tft_post.py")]}
    index = arms.index((arm, seed))+1
    common = dict(out=out, phase="exploratory", arm=f"T{arm}", seed=seed or None, fold=fold, run_id=name,
                  trial_count=index, remaining=len(arms)-index, launch_cost_cents=0, hashes=hashes)
    record(**common, status="started")
    start = time.monotonic()
    try:
        if arm == 0 and frozen is not None:
            q, info, provenance = frozen(d, test, folder)
            hashes.update(provenance)
        elif arm < 2:
            ref = d["scale"][test, 0] if arm == 0 else np.log(d["close"][test])
            q = torch.tensor(np.log(d["price"][test])-ref[:, None, None])
            info = dict(epoch=None)
        else:
            q, info = fit(d, part, arm, seed, fold, folder, max_epochs=max_epochs)
            hashes["best.pt"] = digest(folder/"best.pt")
        if not torch.isfinite(q.exp()).all() or not (q.exp()>0).all():
            raise ValueError("Non-finite forecast")
        crossed = int((q.diff(dim=-1)<0).any(-1).any(-1).sum())
        if arm >= 3 and crossed:
            raise ValueError("Ordered head crossed")
        np.savez_compressed(folder/"predictions.npz", index=test, q=q.numpy())
        hashes["predictions.npz"] = digest(folder/"predictions.npz")
        info.update(crossed=crossed, counts={k:len(v) for k,v in part.items()},
                    last_train=str(d["dates"][d["day"][part["train"][-1]]]),
                    train_days=len(groups(d, part["train"])), seconds=time.monotonic()-start)
        (folder/"metrics.json").write_text(json.dumps(info, indent=2, allow_nan=False))
        hashes["metrics.json"] = digest(folder/"metrics.json")
        record(**common, status="finished", failure=None, epoch=info["epoch"], seconds=info["seconds"])
        print(name, fold, info["epoch"], round(info["seconds"], 2), flush=True)
    except BaseException as exc:
        record(**common, status="failed", failure=repr(exc))
        raise


def main():
    if len(sys.argv) < 2 or not set(sys.argv[1:]) <= set("0123456"):
        raise SystemExit("Choose local exploratory arms, e.g. 0 1 2 3 4 6 5")
    torch.set_num_threads(1)
    d = data()
    for arm, seed in ARMS:
        if str(arm) in sys.argv[1:]:
            for fold in FOLDS:
                run(d, arm, seed, fold)


if __name__ == "__main__":
    main()
