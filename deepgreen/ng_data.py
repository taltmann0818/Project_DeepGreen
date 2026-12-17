"""2024-2025 training/validation panel, CFTC 043602 context and 2026 auxiliary cache."""
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from .build import digest
from .h3_data import ARMS as H3_ARMS, BINARY, CONFIG, DESIGN as H3_DESIGN, FIRST as TEST_FIRST, MODEL, OUT as H3_OUT, PRIOR, ROOT, beta, read, sessions as h3_sessions
from .splits import load, series
from .tft_data import NAMES, tensors
from .wide_control import checked

OUT = Path("reports/tempus-nextgen-2026")
DESIGN = Path("Research/tempus_nextgen_2026.md")
START_CKPT = PRIOR / "E29/final.pt"
SEED = 29

TRAIN_FIRST, TRAIN_LAST, TRAIN_STOP = 2012, 2365, 2371  # 2024-01-02 .. 2025-05-30 (354 dates)
VAL_FIRST, VAL_LAST, VAL_STOP = 2381, 2498, 2504        # 2025-06-23 .. 2025-12-10 (118 dates)
TEST_LAST = 2751                                        # 2026-01-02 .. 2026-12-11 (238 dates)
LO_NG = TRAIN_FIRST - 127                               # 1885
NY = ZoneInfo("America/New_York")


def log(**kw):
    OUT.mkdir(parents=True, exist_ok=True)
    record = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        study="tempus-nextgen-2026",
        holdout_released=True,
        launch_cents=0,
        design=digest(DESIGN),
        **kw,
    )
    with (OUT / "ledger.jsonl").open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f)


def events():
    p = OUT / "ledger.jsonl"
    return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []


def raw_tensors(bars, weekdays):
    """Return unclipped standardized z, clipped x (matching tft_data.tensors), scale, causal static_raw, sigma20, and unclipped regime."""
    if bars.shape[1:] != (128, 5) or weekdays.shape != (len(bars), 33):
        raise ValueError("Invalid context")
    _, hi, lo, c, v = bars.transpose(2, 0, 1)
    c = c.clip(1e-4)
    hi, lo = np.maximum(hi, c), np.minimum(lo, c).clip(1e-4)
    delta = np.diff(c, prepend=c[:, :1], axis=1)
    logs = np.log(c)
    lr = np.diff(logs, prepend=logs[:, :1], axis=1)

    def roll(arr, n, size=30):
        return np.lib.stride_tricks.sliding_window_view(arr[:, -size - n + 1 :], n, axis=1)

    def ratio(a, b, default=50.0, floor=1e-12):
        return np.divide(a, b, out=np.full_like(a, default), where=b > floor)

    def ema(n):
        z = c[:, 0]
        values = []
        for u in c[:, 1:].T:
            z = (2 / (n + 1)) * u + (1 - 2 / (n + 1)) * z
            values.append(z)
        return np.stack(values[-30:], 1)

    def rsi(n):
        d = roll(delta, n)
        return ratio(100 * d.clip(0).sum(-1), abs(d).sum(-1))

    close = c[:, -30:]
    e = ema(5)
    trend = (e - ema(10)) / close
    tp = (hi + lo + c) / 3
    mf = tp * v
    pos = np.diff(tp, prepend=tp[:, :1], axis=1) >= 0
    dollar = roll(c * v, 20)
    high, low = roll(hi, 5, 32).max(-1), roll(lo, 5, 32).min(-1)
    k = ratio(100 * (c[:, -32:] - low), high - low)
    h7, l7 = roll(hi, 7).max(-1), roll(lo, 7).min(-1)
    prev = c - delta
    tr = np.maximum(hi, prev) - np.minimum(lo, prev)
    raw = np.zeros((len(c), 30, 27))
    raw[:, :, 1] = weekdays[:, :30]
    raw[:, :, 9:] = np.stack(
        [
            roll(tr, 5).mean(-1) / close,
            *[logs[:, -30:] - logs[:, -30 - i : -i] for i in (1, 2, 3)],
            roll(c, 5).mean(-1) / close - 1,
            trend,
            rsi(3),
            rsi(7),
            (e - ema(13)) / close,
            4 * roll(c, 10).std(-1) / roll(c, 10).mean(-1),
            np.sqrt(roll(lr**2, 5).mean(-1)),
            np.cumsum(np.sign(delta) * v, axis=1)[:, -30:] / roll(v, 20).mean(-1).clip(1),
            ratio(100 * roll(mf * pos, 5).sum(-1), roll(mf, 5).sum(-1), 50.0, 1e-6),
            ratio(dollar[:, :, -1] - dollar.mean(-1), dollar.std(-1), 0.0, 1e-6),
            k[:, -30:],
            roll(k, 3).mean(-1),
            abs(trend) * 100,
            ratio(-100 * (h7 - close), h7 - l7, -50.0, 0.0),
        ],
        -1,
    )
    mean, sd = raw.mean(1), raw.std(1)
    sd[sd <= 1e-8] = 1.0
    z = np.zeros((len(c), 33, 27), np.float32)
    z[:, :30] = ((raw - mean[:, None]) / sd[:, None]).astype(np.float32)
    z[:, 30:, 1] = ((weekdays[:, 30:] - mean[:, 1:2]) / sd[:, 1:2]).astype(np.float32)
    z[:, :, 0] = 30.0
    x = z.clip(-5.0, 5.0)
    x[:, :, 0] = 30.0
    scale = np.stack([logs[:, -30:].mean(1), logs[:, -30:].std(1).clip(1e-4)], 1).astype(np.float32)

    rv20 = np.sqrt((lr[:, -20:] ** 2).mean(1))
    atr5_raw = raw[:, -1, 9]
    dvol_raw = np.log(c[:, -1] * v[:, -1] + 1.0)
    static_raw = np.stack([np.log(rv20 + 1e-4), np.log(atr5_raw + 1e-4), dvol_raw], 1).astype(np.float32)
    sigma20 = rv20.clip(0.005, 0.25).astype(np.float32)
    # Unclipped causal indicators at decision bar t: [atr_5, real_vol_5, adx_7, bb_width_10]
    regime_raw = raw[:, -1, [9, 19, 25, 18]].astype(np.float32)
    if not (np.isfinite(z).all() and np.isfinite(static_raw).all() and np.isfinite(sigma20).all() and np.isfinite(regime_raw).all()):
        raise ValueError("Invalid features")
    return z, x, scale, static_raw, sigma20, regime_raw


def fetch_cftc():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "cftc_043602.json"
    if path.exists():
        rows = read(path)
    else:
        r = requests.get(
            "https://publicreporting.cftc.gov/resource/gpe5-46if.json",
            params={
                "cftc_contract_market_code": "043602",
                "futonly_or_combined": "FutOnly",
                "$where": "report_date_as_yyyy_mm_dd >= '2023-01-01'",
                "$limit": 2000,
                "$order": "report_date_as_yyyy_mm_dd ASC",
            },
            timeout=30,
        )
        r.raise_for_status()
        rows = r.json()
        path.write_text(json.dumps(rows, indent=2))
    parsed = []
    seen = set()
    for row in rows:
        assert row["cftc_contract_market_code"] == "043602" and row["futonly_or_combined"] == "FutOnly"
        dt = date.fromisoformat(row["report_date_as_yyyy_mm_dd"][:10])
        assert dt not in seen and (not parsed or dt > parsed[-1]["date"])
        seen.add(dt)
        long_p = float(row["lev_money_positions_long"])
        short_p = float(row["lev_money_positions_short"])
        oi = float(row["open_interest_all"])
        assert oi > 0 and 0 <= long_p <= oi and 0 <= short_p <= oi
        # Conservative reconstructed availability: Monday 09:30 ET following Tuesday (or holiday Monday) report date.
        days_to_mon = (7 - dt.weekday()) % 7 or 7
        mon = dt + timedelta(days=days_to_mon)
        known_at = int(datetime(mon.year, mon.month, mon.day, 9, 30, tzinfo=NY).timestamp())
        ratio = (long_p - short_p) / oi
        parsed.append(dict(date=dt, known_at=known_at, ratio=ratio))
    return path, parsed


def cftc_series(days_df, parsed):
    """Align CFTC 043602 causally to each session close+60s with 14-day freshness limit."""
    out = np.zeros((len(days_df), 4), np.float32)  # [ratio, change, age_days, missing_flag]
    idx = -1
    for i, row in enumerate(days_df.itertuples()):
        at = int(row.close_at) + 60
        sess_dt = date.fromisoformat(row.session)
        while idx + 1 < len(parsed) and parsed[idx + 1]["known_at"] <= at:
            idx += 1
        if idx >= 0 and (sess_dt - parsed[idx]["date"]).days <= 14:
            cur = parsed[idx]
            chg = cur["ratio"] - parsed[idx - 1]["ratio"] if idx > 0 and (cur["date"] - parsed[idx - 1]["date"]).days <= 14 else 0.0
            age = float((sess_dt - cur["date"]).days)
            out[i] = [cur["ratio"], chg, age, 0.0]
        else:
            out[i] = [0.0, 0.0, 15.0, 1.0]
    return out


def verify_inputs():
    h3_inputs = read(H3_OUT / "inputs.json")
    for p, h in h3_inputs["files"].items():
        checked(Path(p), h)
    for arm in H3_ARMS:
        checked(H3_OUT / arm / "summary.json", digest(H3_OUT / arm / "summary.json"))
    checked(START_CKPT, "929f6a842aded1b52e15b83ad22540ec28cccb26286838cdcaa053b77c79599d")
    checked(H3_OUT / "evaluation.json", next(e["sha256"] for e in reversed([json.loads(s) for s in (H3_OUT / "ledger.jsonl").read_text().splitlines()]) if e["phase"] == "evaluation"))
    return h3_inputs


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    h3_inputs = verify_inputs()
    panel, plan = load(ROOT, reconstructed=True)
    assert plan["locked"]["first"] == 2628
    days = h3_sessions()
    assert len(days) == 2755
    closes = days.close_at.to_numpy()
    dow = pd.to_datetime(days.session).dt.day_of_week.to_numpy()

    cftc_path, cftc_rows = fetch_cftc()
    cftc_all = cftc_series(days, cftc_rows)
    train_cftc = cftc_all[TRAIN_FIRST : TRAIN_LAST + 1]
    assert (train_cftc[:, 3] == 0).mean() > 0.99
    assert (cftc_all[VAL_FIRST : VAL_LAST + 1, 3] == 0).mean() > 0.99
    assert (cftc_all[TEST_FIRST : TEST_LAST + 1, 3] == 0).mean() > 0.99
    cftc_mean = train_cftc[:, :3].mean(0)
    cftc_sd = train_cftc[:, :3].std(0).clip(1e-6)

    log(
        phase="preflight",
        cftc_sha256=digest(cftc_path),
        start_checkpoint=digest(START_CKPT),
        train=[TRAIN_FIRST, TRAIN_LAST, TRAIN_STOP],
        val=[VAL_FIRST, VAL_LAST, VAL_STOP],
        test=[TEST_FIRST, TEST_LAST],
    )

    cols = ["symbol", "session_index", "open", "high", "low", "close", "volume", "received_at"]
    df = pq.read_table(
        ROOT / "snapshot/ohlcv.parquet",
        columns=cols,
        filters=[("session_index", ">=", LO_NG), ("session_index", "<", 2754), ("symbol", "in", sorted(set(panel.maps) | {"SPY"}))],
    ).to_pandas()
    df = pd.concat([df, pd.read_parquet(H3_OUT / "dec16.parquet", columns=cols)], ignore_index=True)
    assert df.session_index.min() == LO_NG and df.session_index.max() == 2754
    assert not df.duplicated(["symbol", "session_index"]).any()

    names = np.array(sorted(set(df.symbol)))
    bars = np.full((len(names), 2755 - LO_NG, 5), np.nan)
    bars[np.searchsorted(names, df.symbol.values), df.session_index.values - LO_NG] = df[cols[2:7]].to_numpy()
    spy = bars[np.searchsorted(names, "SPY")]
    assert np.isfinite(spy).all() and (spy[:, 4] > 0).all()

    by_day = {t: [] for t in (*range(TRAIN_FIRST, TRAIN_LAST + 1), *range(VAL_FIRST, VAL_LAST + 1))}
    for ticker, frame in df.groupby("symbol"):
        if ticker == "SPY":
            continue
        ix = int(np.searchsorted(names, ticker))
        for first, last, stop, role in [
            (TRAIN_FIRST, TRAIN_LAST, TRAIN_STOP, "train"),
            (VAL_FIRST, VAL_LAST, VAL_STOP, "validation"),
        ]:
            for row in series(frame, panel, ticker, closes, 128, 3, first, last, role, int(closes[stop - 1]) + 61, {}, ()):
                t = int(np.searchsorted(closes, row.at - 60))
                assert first <= t <= last
                by_day[t].append((ix, row.issuer, row.log_returns if row.label_known else [np.nan] * 3))
    del df

    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)
    manifest = {}
    static_sum = np.zeros(3, dtype=np.float64)
    static_sq = np.zeros(3, dtype=np.float64)
    static_cnt = 0
    regime_train = []

    for t in sorted(by_day):
        rows = by_day[t]
        j, issuer, y = map(np.array, zip(*rows))
        assert len(j) == len(set(issuer)) == len(set(j)) and len(j) > 100
        k = t - LO_NG
        raw = bars[j, k - 127 : k + 1]
        assert np.isfinite(raw).all() and (raw[:, :, 4] > 0).all()
        wd = np.tile(dow[t - 29 : t + 4], (len(j), 1))
        z, x_chk, scale, static_raw, sigma20, reg_raw = raw_tensors(raw, wd)
        if t in (TRAIN_FIRST, VAL_FIRST, VAL_LAST):
            x_ref, s_ref = tensors(raw, wd)
            np.testing.assert_allclose(x_chk, x_ref, atol=1e-6)
            np.testing.assert_allclose(scale, s_ref, atol=1e-6)
        b = beta(bars[j, k - 60 : k + 1, 3], spy[k - 60 : k + 1, 3])
        assert np.isfinite(b).all()
        mr = spy[k + 1 : k + 4, 3]
        residual = y[:, 2] - b * np.log(mr[-1] / spy[k, 3])
        reg_day = np.median(reg_raw, axis=0).astype(np.float32)

        if TRAIN_FIRST <= t <= TRAIN_LAST:
            assert np.isfinite(residual).all()
            static_sum += static_raw.sum(0, dtype=np.float64)
            static_sq += (static_raw.astype(np.float64) ** 2).sum(0)
            static_cnt += len(static_raw)
            regime_train.append(reg_day)

        if t == VAL_FIRST:
            # Physically truncated prefix verification on full cross-section at val start.
            pre = pq.read_table(
                ROOT / "snapshot/ohlcv.parquet",
                columns=cols[:7],
                filters=[("session_index", ">=", t - 127), ("session_index", "<=", t), ("symbol", "in", names[j].tolist())],
            ).to_pandas()
            pz, _, ps, pstat, psig, preg = raw_tensors(
                pre.sort_values(cols[:2])[cols[2:7]].to_numpy().reshape(-1, 128, 5), wd
            )
            np.testing.assert_array_equal(z, pz)
            np.testing.assert_array_equal(scale, ps)
            np.testing.assert_array_equal(static_raw, pstat)
            np.testing.assert_array_equal(sigma20, psig)
            np.testing.assert_array_equal(reg_raw, preg)
            np.savez(OUT / f"prefix-{t}.npz", z=pz, scale=ps, static_raw=pstat, sigma20=psig, regime=np.median(preg, 0))

        path = cache / f"{t}.npz"
        np.savez(
            path,
            day=np.full(len(j), t),
            ticker=names[j],
            issuer=issuer,
            z=z,
            scale=scale,
            y=y.astype(np.float32),
            beta=b.astype(np.float32),
            residual=residual.astype(np.float32),
            static_raw=static_raw,
            sigma20=sigma20,
            regime_raw=reg_day,
        )
        manifest[str(t)] = digest(path)
        if len(manifest) % 50 == 0:
            print("built train/val", t, len(j), flush=True)

    # Also build auxiliary cache (z, static_raw, sigma20, regime_raw) for the 2026 test path (2514..2751),
    # verifying bit-exact parity against reports/tempus-h3-2026/cache/{t}.npz!
    aux = OUT / "aux2026"
    aux.mkdir(exist_ok=True)
    aux_manifest = {}
    for t in range(TEST_FIRST, TEST_LAST + 1):
        h3p = H3_OUT / "cache" / f"{t}.npz"
        checked(h3p, h3_inputs["cache"][str(t)])
        with np.load(h3p) as f:
            tkr = f["ticker"]
            x_h3 = f["x"]
            s_h3 = f["scale"]
        j = np.searchsorted(names, tkr)
        assert np.array_equal(names[j], tkr)
        k = t - LO_NG
        raw = bars[j, k - 127 : k + 1]
        wd = np.tile(dow[t - 29 : t + 4], (len(j), 1))
        z, x_chk, scale, static_raw, sigma20, reg_raw = raw_tensors(raw, wd)
        np.testing.assert_allclose(x_chk, x_h3, atol=1e-6)
        np.testing.assert_allclose(scale, s_h3, atol=1e-6)
        reg_day = np.median(reg_raw, axis=0).astype(np.float32)
        if t in (TEST_FIRST, 2628, TEST_LAST):
            pre = pq.read_table(
                ROOT / "snapshot/ohlcv.parquet",
                columns=cols[:7],
                filters=[("session_index", ">=", t - 127), ("session_index", "<=", t), ("symbol", "in", tkr.tolist())],
            ).to_pandas()
            pz, _, ps, pstat, psig, preg = raw_tensors(
                pre.sort_values(cols[:2])[cols[2:7]].to_numpy().reshape(-1, 128, 5), wd
            )
            np.testing.assert_array_equal(z, pz)
            np.testing.assert_array_equal(scale, ps)
            np.savez(OUT / f"prefix-{t}.npz", z=pz, scale=ps, static_raw=pstat, sigma20=psig, regime=np.median(preg, 0))
        ap = aux / f"{t}.npz"
        np.savez(ap, z=z, static_raw=static_raw, sigma20=sigma20, regime_raw=reg_day)
        aux_manifest[str(t)] = digest(ap)
        if (t - TEST_FIRST) % 50 == 0:
            print("built aux2026", t, len(j), flush=True)

    static_mean = (static_sum / static_cnt).astype(np.float32)
    static_sd = np.sqrt(np.maximum(static_sq / static_cnt - static_mean.astype(np.float64) ** 2, 1e-8)).astype(np.float32)
    regime_mat = np.stack(regime_train)
    regime_mean = regime_mat.mean(0).astype(np.float32)
    regime_sd = regime_mat.std(0).clip(1e-6).astype(np.float32)

    # Fit CFTC standardized daily table across all 2755 sessions using train-only stats.
    cftc_norm = np.zeros_like(cftc_all)
    cftc_norm[:, :3] = (cftc_all[:, :3] - cftc_mean) / cftc_sd
    missing_mask = cftc_all[:, 3] > 0.5
    cftc_norm[missing_mask, :3] = 0.0
    cftc_norm[:, 3] = cftc_all[:, 3]
    cftc_npy = OUT / "cftc_features.npy"
    np.save(cftc_npy, cftc_norm)

    info = dict(
        design=digest(DESIGN),
        start_checkpoint=digest(START_CKPT),
        cftc_json=digest(cftc_path),
        cftc_features=digest(cftc_npy),
        cftc_mean=cftc_mean.tolist(),
        cftc_sd=cftc_sd.tolist(),
        static_mean=static_mean.tolist(),
        static_sd=static_sd.tolist(),
        regime_mean=regime_mean.tolist(),
        regime_sd=regime_sd.tolist(),
        train_days=list(range(TRAIN_FIRST, TRAIN_LAST + 1)),
        val_days=list(range(VAL_FIRST, VAL_LAST + 1)),
        test_days=list(range(TEST_FIRST, TEST_LAST + 1)),
        cache=manifest,
        aux2026=aux_manifest,
    )
    inputs_path = OUT / "inputs.json"
    inputs_path.write_text(json.dumps(info, indent=2))
    log(phase="features", status="verified", inputs=digest(inputs_path), train_rows=static_cnt)
    print("Done ng_data:", static_cnt, "train rows;", len(manifest), "train/val days;", len(aux_manifest), "test aux days.")


if __name__ == "__main__":
    build()
