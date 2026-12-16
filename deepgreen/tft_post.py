"""Cached T4 representations for the paired RL and extra-supervision controls."""
import json
import time

import numpy as np
import torch

from .build import digest
from .tft_data import OUT
from .tft_model import pinball, translate, sigma, weights, risk_score, ranks, rollout, policy_loss


def preceding(d, ref, g, beta):
    """Include dropped issuers at zero and use the previous T4 portfolio, never sampled actions."""
    prev = torch.zeros(len(ref))
    exits = torch.zeros_like(prev)
    book = {}
    for j in g:
        ids = d["issuer"][j]
        prev[j] = torch.tensor([book.get(i, 0.) for i in ids])
        exits[j] = sum(abs(book[i]) for i in book.keys()-set(ids))
        score = risk_score(ref[j, 2, 3], beta[j], sigma(ref[j, 2]))
        book = dict(zip(ids, weights(ranks(score)).tolist()))
    return prev, exits


def continuation(d, part, arm, seed, fold, folder, model, x, y, r, scale, g):
    from .tft_train import batches, groups, objective, update, validate, prefix_check
    tr, val, test = (part[k] for k in ("train", "validation", "test"))
    base = OUT/f"T4-{seed}"/fold/"best.pt"
    model.load_state_dict(torch.load(base, weights_only=True))
    model.eval().requires_grad_(False)
    model.final.requires_grad_(True)
    model.median.requires_grad_(True)
    # Keep dropout off in both continuations, including likelihood recomputation.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    beta = torch.tensor(d["beta"], dtype=torch.float32)
    y = y*scale
    with torch.no_grad():
        h = torch.zeros(len(x), 3, 64)
        for ix in (tr, val):
            for j in np.array_split(ix, (len(ix)+255)//256):
                h[j] = model.encode(x[j])[0]
        ref = model.decode(h)*scale
        floor = pinball(ref[tr, 2], y[tr, 2]).mean().clamp_min(1e-8)
        prev, exits = preceding(d, ref, g, beta)
        base_val = validate(ref[val], y[val])
        std = .25*sigma(ref[:, 2])

    def med(j):
        return model.median(model.final(h[j])).squeeze(-1)*scale

    def kl(m, j):
        return .5*((m[:, 2]-ref[j, 2, 3])/std[j]).square().mean()

    curves = []
    selected = 0
    best = np.inf
    torch.save(model.state_dict(), folder/"best.pt")
    budget = 5
    if arm == 5:
        budget = len(json.loads((OUT/f"T6-{seed}"/fold/"metrics.json").read_text())["curves"])
    for epoch in range(1, budget+1):
        stats, losses = [], []
        for j, lengths in batches(g, seed, epoch):
            if arm == 6:
                old = med(j)[:, 2].detach()
                latent, adv, keep, components = rollout(old, ref[j], y[j], r[j], beta[j],
                                                         prev[j], exits[j], lengths, floor)
                stats.append(components)
            for _ in range(2):
                mean = med(j)
                q = translate(ref[j], mean)
                sup = objective(q/scale, y[j]/scale, r[j], lengths, True)
                if arm == 6:
                    policy = policy_loss(mean[:, 2], old, std[j], latent, adv, keep, lengths)
                    loss = policy+.05*kl(mean, j)+.1*sup
                else:
                    loss = sup
                update(model, opt, loss)
                losses.append(loss.item())
        with torch.no_grad():
            metrics = validate(translate(ref[val], med(val)), y[val])
            metrics.update(kl=kl(med(tr), tr).item(), val_kl=kl(med(val), val).item(),
                           epoch=epoch, train_loss=float(np.mean(losses)), updates=len(losses))
            if stats:
                values = torch.stack(stats)
                keys = ["reward", "ic", "spread_bp", "turnover", "relative_pinball", "reward_sd"]
                metrics.update(zip(keys, values[:, :-1].mean(0).tolist()))
                metrics["skipped"] = int(values[:, -1].sum())
        curves.append(metrics)
        if arm == 6 and (max(metrics["kl"], metrics["val_kl"]) > .05 or
                         any(metrics[k] < base_val[k]-.10 for k in ("coverage80", "coverage96"))):
            metrics["stop"] = "KL or coverage limit"
            break
        if metrics["pinball"] < best:
            best, selected = metrics["pinball"], epoch
            torch.save(model.state_dict(), folder/"best.pt")
    model.load_state_dict(torch.load(folder/"best.pt", weights_only=True))
    reference = type(model)(True).eval()
    reference.load_state_dict(torch.load(base, weights_only=True))

    def forecast(j):
        z = model.encode(x[j])[0]
        return translate(reference.decode(z)*scale, model.median(model.final(z)).squeeze(-1)*scale)

    with torch.no_grad():
        start = time.perf_counter()
        q = torch.cat([forecast(j) for j in np.array_split(test, (len(test)+255)//256)])
        latency = 1e6*(time.perf_counter()-start)/len(test)
        prefix = forecast(groups(d, test)[0])
    return q, dict(epoch=selected, curves=curves, scale=scale, base_sha256=digest(base),
                   trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   us_per_row=latency, prefix_error=prefix_check(q, prefix))
