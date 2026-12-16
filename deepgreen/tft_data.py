"""Local exploratory TFT input adapter for the frozen SIP snapshot."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import onnxruntime as ort

from .build import digest
from .splits import load, series, schedules

ROOT = Path("data/sip-20261215")
MODEL = Path("Models/Tempus_v3/tft_20250628_122613_6d872b_fp8.onnx")
CONFIG = MODEL.parent / "onnx_bundle/config.yaml"
OUT = Path("reports/tempus-v1/exploratory")
CORE_OUT = OUT.parent/"core164"
FOLDS = ("tft_1", "tft_2", "tft_3")
NAMES = """encoder_length day_of_week sent_count_T0 sent_mean_T0 sent_vol_T0
sent_sum_3d buzz_score_T0 pos_ratio_T0 neg_ratio_T0 atr_5 log_ret_1 log_ret_2
log_ret_3 sma_5_close ema_fast5_slow10 rsi_3 rsi_7 macd_fast5_slow13 bb_width_10
real_vol_5 obv mfi_5 dollar_vol_z stoch_k_5 stoch_d_5 adx_7 williams_r_7""".split()


def tensors(bars, weekdays):
    """Rust dc529b2 build_causal_tft_row, no event, no scaler. Batch of 128-bar prefixes."""
    if bars.shape[1:] != (128, 5) or weekdays.shape != (len(bars), 33):
        raise ValueError("Invalid context")
    _, hi, lo, c, v = bars.transpose(2, 0, 1)
    c = c.clip(1e-4)
    hi, lo = np.maximum(hi, c), np.minimum(lo, c).clip(1e-4)
    delta = np.diff(c, prepend=c[:, :1], axis=1)
    logs = np.log(c)
    lr = np.diff(logs, prepend=logs[:, :1], axis=1)

    def roll(x, n, size=30):
        return np.lib.stride_tricks.sliding_window_view(x[:, -size-n+1:], n, axis=1)

    def ratio(x, y, default=50., floor=1e-12):
        return np.divide(x, y, out=np.full_like(x, default), where=y > floor)

    def ema(n):
        z = c[:, 0]
        values = []
        for u in c[:, 1:].T:
            z = (2/(n+1))*u + (1-2/(n+1))*z
            values.append(z)
        return np.stack(values[-30:], 1)

    def rsi(n):
        d = roll(delta, n)
        return ratio(100*d.clip(0).sum(-1), abs(d).sum(-1))

    close = c[:, -30:]
    e = ema(5)
    trend = (e-ema(10))/close
    tp = (hi+lo+c)/3
    mf = tp*v
    pos = np.diff(tp, prepend=tp[:, :1], axis=1) >= 0
    dollar = roll(c*v, 20)
    high, low = roll(hi, 5, 32).max(-1), roll(lo, 5, 32).min(-1)
    k = ratio(100*(c[:, -32:]-low), high-low)
    h7, l7 = roll(hi, 7).max(-1), roll(lo, 7).min(-1)
    prev = c-delta
    tr = np.maximum(hi, prev)-np.minimum(lo, prev)
    raw = np.zeros((len(c), 30, 27))
    raw[:, :, 1] = weekdays[:, :30]
    raw[:, :, 9:] = np.stack([
        roll(tr, 5).mean(-1)/close,
        *[logs[:, -30:]-logs[:, -30-i:-i] for i in (1, 2, 3)],
        roll(c, 5).mean(-1)/close-1, trend, rsi(3), rsi(7), (e-ema(13))/close,
        4*roll(c, 10).std(-1)/roll(c, 10).mean(-1), np.sqrt(roll(lr**2, 5).mean(-1)),
        np.cumsum(np.sign(delta)*v, axis=1)[:, -30:]/roll(v, 20).mean(-1).clip(1),
        ratio(100*roll(mf*pos, 5).sum(-1), roll(mf, 5).sum(-1), 50., 1e-6),
        ratio(dollar[:, :, -1]-dollar.mean(-1), dollar.std(-1), 0., 1e-6),
        k[:, -30:], roll(k, 3).mean(-1), abs(trend)*100, ratio(-100*(h7-close), h7-l7, -50., 0.)
    ], -1)
    mean, sd = raw.mean(1), raw.std(1)
    sd[sd <= 1e-8] = 1.
    x = np.zeros((len(c), 33, 27), np.float32)
    x[:, :30] = ((raw-mean[:, None])/sd[:, None]).clip(-5, 5)
    x[:, 30:, 1] = ((weekdays[:, 30:]-mean[:, 1:2])/sd[:, 1:2]).clip(-5, 5)
    x[:, :, 0] = 30
    scale = np.stack([logs[:, -30:].mean(1), logs[:, -30:].std(1).clip(1e-4)], 1)
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return x, scale.astype(np.float32)


def baseline():
    if digest(MODEL) != '288a4a15d7bdafbca75f724331db0a82ca4ba6d8111996d9add0902e16ca56c0':
        raise ValueError("Changed Tempus graph")
    config = json.loads(CONFIG.read_bytes())
    if config["x_reals"]["value"] != NAMES or config["embedding_labels"]["value"]["sic_sector"]["Unknown"] != 11:
        raise ValueError("TFT schema mismatch")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    return ort.InferenceSession(str(MODEL), opt, providers=["CPUExecutionProvider"])


def prices(session, x, scale):
    n = len(x)
    feed = dict(enc_cont=x[:, :30], dec_cont=x[:, 30:], target_scale=scale,
                enc_cat=np.full((n, 30, 1), 11, np.int64), dec_cat=np.full((n, 3, 1), 11, np.int64),
                enc_len=np.full(n, 30, np.int64), dec_len=np.full(n, 3, np.int64))
    q, = session.run(["output"], feed)
    if q.shape != (n, 3, 7) or not np.isfinite(q).all() or (q <= 0).any():
        raise ValueError("Invalid ONNX prices")
    return q


def core_symbols():
    names = Path("deepgreen/core.txt").read_text().split()
    if len(set(names)) != 164 or len(names) != 164 or "SPY" in names:
        raise ValueError("Expected exactly 164 unique core names, excluding the benchmark")
    return names


def prepare(*, full_core=False):
    out = CORE_OUT if full_core else OUT
    panel, plan = load(ROOT, reconstructed=True)
    sessions = pd.read_csv(ROOT/"snapshot/sessions.csv")
    if plan != schedules(sessions.session.tolist()) or plan["locked"]["first"] != 2628:
        raise ValueError("Unexpected fold manifest")
    stop = plan["folds"]["tft_3"]["blocks"]["test"]["stop"]
    if stop != 775 or stop >= plan["locked"]["first"]:
        raise ValueError("Development boundary changed")
    names = core_symbols()
    if not full_core:
        names = sorted(names, key=lambda s: hashlib.sha256(s.encode()).digest())[:32]
    sessions = sessions.iloc[:stop]
    closes = sessions.close_at.to_numpy()
    dow = pd.to_datetime(sessions.session).dt.day_of_week.to_numpy()
    frame = pq.read_table(ROOT/"snapshot/ohlcv.parquet", filters=[
        ("session_index", "<", stop), ("symbol", "in", names+["SPY"])],
        columns=["symbol", "session_index", "open", "high", "low", "close", "volume", "received_at"]).to_pandas()
    groups = frame.groupby("symbol")
    spy = groups.get_group("SPY").sort_values("session_index")
    if not np.array_equal(spy.session_index, np.arange(stop)) or (spy.volume <= 0).any():
        raise ValueError("Incomplete benchmark")
    market = np.log(spy.close.to_numpy())
    rows = []
    for symbol, bars in groups:
        if symbol == "SPY":
            continue
        for item in series(bars.sort_values("session_index"), panel, symbol, closes, 128, 3, 0,
                           stop-4, "validation", int(closes[-1])+61, {}, ()):
            day = int(closes.searchsorted(item.at-60))
            rows.append((day, item.issuer, item))
    rows.sort(key=lambda r: r[:2])
    if len({r[:2] for r in rows}) != len(rows):
        raise ValueError("Issuer appears twice on a session")
    day = np.array([r[0] for r in rows])
    issuer = np.array([r[1] for r in rows])
    ticker = np.array([r[2].ticker for r in rows])
    y = np.array([r[2].log_returns if r[2].log_returns is not None else [np.nan]*3 for r in rows])
    known = np.array([r[2].label_known or -1 for r in rows])
    valid = np.isfinite(y).all(1)
    assert np.all(known[valid] == closes[day[valid]+3]+60)
    bars = np.stack([r[2].bars for r in rows])
    weeks = dow[day[:, None]+np.arange(-29, 4)]
    blocks = [tensors(bars[i:i+512], weeks[i:i+512]) for i in range(0, len(rows), 512)]
    x, scale = (np.concatenate(a) for a in zip(*blocks))
    market_r = np.diff(market)[day[:, None]+np.arange(-60, 0)]
    market_r -= market_r.mean(1, keepdims=True)
    beta = (np.diff(np.log(bars[:, -61:, 3]), axis=1)*market_r).sum(1)/(market_r**2).sum(1)
    residual = y[:, 2]-beta*(market[day+3]-market[day])
    print("development rows", len(rows), "labeled", valid.sum(), "issuers", len(set(issuer)), flush=True)
    session = None if full_core else baseline()
    test = np.zeros(len(day), bool)
    for f in FOLDS:
        b = plan["folds"][f]["blocks"]["test"]
        test |= (day >= b["first"]) & (day <= b["last"])
    ix = np.flatnonzero(test)
    price = np.full((len(rows), 3, 7), np.nan)
    if session is not None:
        for t in np.unique(day[ix]):
            j = ix[day[ix] == t]
            price[j] = prices(session, x[j], scale[j])
    # Rebuild the first test date of each fold from physically truncated histories.
    prefixes = []
    for f in FOLDS:
        t = plan["folds"][f]["blocks"]["test"]["first"]
        j = np.flatnonzero(day == t)
        history = np.stack([groups.get_group(s).loc[lambda b: b.session_index <= t].sort_values(
            "session_index").tail(128)[["open", "high", "low", "close", "volume"]].to_numpy() for s in ticker[j]])
        a, b = tensors(history, np.tile(dow[t-29:t+4], (len(j), 1)))
        np.testing.assert_array_equal(x[j], a)
        np.testing.assert_array_equal(scale[j], b)
        check = dict(day=t, rows=len(j), features_equal=True)
        if session is not None:
            pq0 = prices(session, a, b)
            err = abs(np.log(pq0/price[j])).max()
            assert err <= 1e-5, err
            check["max_log_error"] = float(err)
        prefixes.append(check)
    print("Test decisions", len(ix), prefixes)
    path = out/"inputs.npz"
    with path.open("xb") as fp:
        save = np.savez if full_core else np.savez_compressed
        save(fp, day=day, ticker=ticker, issuer=issuer, y=y, known=known, x=x,
             scale=scale, beta=beta, residual=residual, close=bars[:, -1, 3],
             dates=sessions.session.to_numpy(str), at=closes+60,
             **({} if full_core else {"price": price}))
    summary = dict(exploratory=True, reconstructed=True, symbols=names, prefixes=prefixes,
                   features=dict(zip(NAMES, (x[:, :30]!=0).mean((0,1)).tolist())),
                   files={str(p):digest(p) for p in [path, MODEL, CONFIG, Path("deepgreen/tft_data.py"),
                   Path("deepgreen/core.txt"), ROOT/"panel/assignments.parquet", ROOT/"snapshot/manifest.json",
                   ROOT/"panel/manifest.json", ROOT/"snapshot/sessions.csv",
                   ROOT/"snapshot/ohlcv.parquet", ROOT/"panel/splits.json", ROOT/"panel/reference.json",
                   Path("Research/tft_architecture_rl_experiment.md"), out/"protocol.md"]})
    (out/"data.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    prepare()
