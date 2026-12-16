"""Paired local development analysis. No model selection on evaluation outcomes."""
import json
import numpy as np
import pandas as pd

from .build import digest
from .tft_train import data, split, groups, ARMS, SEEDS
from .tft_data import OUT, FOLDS
from .tft_model import LEVELS

FAMILY = [(1,0), (2,1), (3,2), (4,3), (6,4), (6,5), (6,0)]
PAIRS = FAMILY+[(6,1), (2,0), (3,0), (4,0), (5,0), (4,1), (5,4)]
KEYS = ["ic", "raw_ic", "direction", "spread_bp", "turnover", "net_bp", "pinball",
        "coverage80", "coverage96"]


def rank(x):
    return np.sign(x[:, None]-x[None, :]).sum(1)/(len(x)-1)


def correlation(a, b):
    den = np.linalg.norm(a)*np.linalg.norm(b)
    if den == 0:
        raise ValueError("Undefined rank")
    return a.dot(b)/den


def evaluate(d, keys, forecasts, predictions=None):
    book = {}
    for j in groups(d, keys):
        q = forecasts[j]
        n = len(j)
        m = q[:, 2, 3]
        beta = d["beta"][j]
        b = beta-beta.mean()
        v = ((q[:, 2, -1]-q[:, 2, 0])/4.107497821263645).clip(1e-4)
        score = (m-m.mean()-b*((m-m.mean())@b)/max(b@b, 1e-9))/v
        if predictions is not None:
            predictions.append(pd.DataFrame(dict(
                date=d["dates"][d["day"][j]], ticker=d["ticker"][j], issuer=d["issuer"][j],
                at=d["at"][d["day"][j]], close=d["close"][j], score=rank(score),
                h3_realized=d["y"][j, 2], h3_residual=d["residual"][j],
                **{f"h{h+1}_q{round(level*100):02d}":q[:, h, k] for h in range(3)
                   for k, level in enumerate(LEVELS.tolist())})))
        ok = np.isfinite(d["residual"][j])
        # Fit the score transformation on all decisions before outcome matching.
        q, score, m, j = q[ok], score[ok], m[ok], j[ok]
        residual, y = d["residual"][j], d["y"][j]
        if len(j) < 10:
            raise ValueError("Too few matched issuers")
        k = len(j)//5
        order = np.argsort(score, kind="stable")
        w = np.zeros(len(j))
        w[order[:k]], w[order[-k:]] = -1/k, 1/k
        portfolio = dict(zip(d["issuer"][j], w))
        turn = .5*sum(abs(portfolio.get(s, 0)-book.get(s, 0)) for s in book.keys()|portfolio.keys())
        book = portfolio
        spread = 10000*w@residual
        err = y[:, :, None]-q
        pb = np.maximum(err*LEVELS.numpy(), err*(LEVELS.numpy()-1)).mean()
        yield dict(day=d["dates"][d["day"][j[0]]], matched=len(j), missing=n-len(j),
                   ic=correlation(rank(score), rank(residual)),
                   raw_ic=correlation(rank(m), rank(residual)),
                   direction=(m*y[:, 2]>0)[y[:, 2]!=0].mean(), spread_bp=spread,
                   turnover=turn, net_bp=spread-5*turn, pinball=pb,
                   coverage80=((q[:, :, 1]<=y)&(y<=q[:, :, 5])).mean(),
                   coverage96=((q[:, :, 0]<=y)&(y<=q[:, :, 6])).mean())


def bootstrap(seed=1702943):
    """Draw five-session moving blocks within each fold, preserving its date count."""
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, 59, (10000, 3, 13, 1))+np.arange(5)
    ix = ix.reshape(10000, 3, -1)[:, :, :63]+np.arange(3)[None, :, None]*63
    counts = np.zeros((10000, 189))
    np.add.at(counts, (np.arange(10000)[:, None], ix.reshape(10000, -1)), 1.)
    return counts/189


def compare(daily, pairs=PAIRS, family_size=len(FAMILY)):
    weights = bootstrap()
    bydate = daily.groupby(["arm", "fold", "day"])[KEYS].mean()
    byseed = daily.groupby(["arm", "seed"])[KEYS].mean()
    rows = []
    for a, b in pairs:
        a, b = f"T{a}", f"T{b}"
        delta = bydate.loc[a]-bydate.loc[b]
        if len(delta) != 189 or delta.isna().any().any():
            raise ValueError("Incomplete paired calendar")
        boot = weights@delta.values
        means = delta.mean()
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        row = dict(pair=f"{a}-{b}", **means.to_dict())
        for i, key in enumerate(KEYS):
            row[key+"_lo"], row[key+"_hi"] = lo[i], hi[i]
        row["p_ic"] = (1+np.sum(boot[:, 0]-means.ic >= means.ic))/10001
        row["pinball_pct"] = 100*means.pinball/bydate.loc[b].pinball.mean()
        row["coverage_error_pp"] = 100*max(
            abs(bydate.loc[a][k].mean()-target)-abs(bydate.loc[b][k].mean()-target)
            for k,target in (("coverage80", .80), ("coverage96", .96)))
        row["positive_net_seeds"] = sum(byseed.loc[(a, s if a != "T1" else 0), "net_bp"] >
                                        byseed.loc[(b, s if b not in ("T0","T1") else 0), "net_bp"]
                                        for s in SEEDS) if a != "T1" else None
        full = daily[daily.missing == 0].groupby("arm")[["ic", "net_bp"]].mean()
        row["complete_ic"], row["complete_net_bp"] = full.loc[a]-full.loc[b]
        rows.append(row)
    result = pd.DataFrame(rows).set_index("pair")
    p = result.iloc[:family_size].p_ic.sort_values()
    result["holm_ic"] = (p*np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return result


def check_stopping(curves, selected):
    """Require the first validation minimum and exactly five unimproved epochs or the cap."""
    if not 1 <= len(curves) <= 30:
        raise ValueError("Invalid training length")
    best, chosen = np.inf, 0
    for n, row in enumerate(curves, 1):
        if row["epoch"] != n or not np.isfinite(row["pinball"]):
            raise ValueError("Incomplete curve")
        if row["pinball"] < best:
            best, chosen = row["pinball"], n
        if n-chosen >= 5 and n != len(curves):
            raise ValueError("Training continued past the stopping rule")
    if chosen != selected or (n < 30 and n-chosen != 5):
        raise ValueError("Invalid selection or premature stop")


def main(*, full_core=False):
    if full_core:
        from .tft_core import ARMS as arms, OUT as out, checked_data
        d = checked_data()
    else:
        out, arms, d = OUT, ARMS, data()
    records = [json.loads(line) for line in (out/"ledger.jsonl").read_text().splitlines()]
    done = {(r["run_id"], r["fold"]):r for r in records if r.get("status")=="finished"}
    assert len(done) == len(arms)*len(FOLDS)
    series, curves, runs, predictions = [], [], [], []
    for arm, seed in arms:
        name = f"T{arm}-{seed or 'frozen'}"
        q = np.full((len(d["day"]), 3, 7), np.nan)
        for fold in FOLDS:
            folder = out/name/fold
            hashes = done[name, fold]["hashes"]
            for file in ("best.pt", "metrics.json", "predictions.npz", "prices.npy"):
                if file in hashes and digest(folder/file) != hashes[file]:
                    raise ValueError(f"Changed {folder/file}")
            ix = split(d, fold)["test"]
            with np.load(folder/"predictions.npz") as archive:
                np.testing.assert_array_equal(ix, archive["index"])
                q[ix] = archive["q"]
            assert np.isfinite(q[ix]).all()
            meta = dict(arm=f"T{arm}", seed=seed, fold=fold)
            info = json.loads((folder/"metrics.json").read_bytes())
            if full_core and arm == 0:
                prices = np.load(folder/"prices.npy")
                np.testing.assert_array_equal(q[ix], np.log(prices)-d["scale"][ix, 0, None, None])
            elif arm < 2:
                path = out/"rust"/fold
                rust = json.loads((path/"verified.json").read_bytes())
                if digest(path/"predictions.npz") != rust["predictions"]:
                    raise ValueError("Rust prediction digest changed")
                with np.load(path/"predictions.npz") as a:
                    np.testing.assert_array_equal(ix, a["index"])
                    q[ix] = a[f"T{arm}"]
                info.update(crossed=rust["crossed"], runtime="dc529b2")
            else:
                if full_core:
                    check_stopping(info["curves"], info["epoch"])
                    info["epochs_run"] = len(info["curves"])
                    info["best_pinball"] = info["curves"][info["epoch"]-1]["pinball"]
                verify = json.loads((folder/"verification.json").read_bytes())
                assert verify["onnx"] == digest(folder/"candidate.onnx")
                assert verify["checkpoint"] == hashes["best.pt"]
                assert verify["max_log_error"] <= 1e-5 and not verify["rank_flips"]
                info.update(onnx_error=verify["max_log_error"], rank_flips=verify["rank_flips"])
            if arm >= 5:
                assert info["base_sha256"] == done[f"T4-{seed}", fold]["hashes"]["best.pt"]
            for row in info.pop("curves", []):
                curves.append(dict(**meta, selected=row["epoch"]==info["epoch"], **row))
            runs.append(dict(**meta, **info))
            frames = []
            series.extend(dict(**meta, **row) for row in evaluate(d, ix, q, frames))
            predictions.append(pd.concat(frames, ignore_index=True).assign(**meta))
    daily = pd.DataFrame(series)
    assert len(daily)==len(arms)*189
    panel = pd.concat(predictions, ignore_index=True)
    assert not panel.duplicated(["arm", "seed", "issuer", "date"]).any()
    if full_core:
        coverage = pd.read_csv(out/"coverage.csv").set_index("ticker")
        for _, rows in panel.groupby(["arm","seed"]):
            matched = rows.groupby("ticker").h3_realized.count().reindex(coverage.index, fill_value=0)
            np.testing.assert_array_equal(coverage.matched, matched)
    panel.to_parquet(out/"predictions.parquet", compression="zstd", index=False)
    pd.DataFrame(curves).to_csv(out/"learning.csv", index=False)
    pd.DataFrame(runs).to_csv(out/"fits.csv", index=False)
    daily.to_csv(out/"daily.csv", index=False)
    daily.groupby(["arm","seed","fold"])[KEYS].mean().to_csv(out/"folds.csv")
    daily.groupby(["arm","seed"])[KEYS].mean().to_csv(out/"seeds.csv")
    summary = daily.groupby("arm")[KEYS].mean()
    pairs = compare(daily, [(2,0)], 1) if full_core else compare(daily)
    summary.to_csv(out/"summary.csv")
    pairs.to_csv(out/"contrasts.csv")
    print(summary.to_string())
    print(pairs[["ic","ic_lo","ic_hi","net_bp","net_bp_lo","net_bp_hi","holm_ic"]].to_string())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core164", action="store_true")
    main(full_core=parser.parse_args().core164)
