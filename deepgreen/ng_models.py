"""NextGen TFT architectures, losses, E29 warm-starting and online ACI-GLCP calibration."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .tft_model import LEVELS, Residual, TFT, WIDTH, pinball, risk_score

SCALE = 0.020806814738474084
TAIL_WEIGHTS = torch.tensor([1.5, 1.5, 1.0, 1.0, 1.0, 1.5, 1.5])
DEAD_SENTIMENT = slice(1, 8)  # indices 1..7 in x[:, :, 1:] correspond to sent_count_T0 .. neg_ratio_T0


class RMSNorm(nn.Module):
    def __init__(self, dim=WIDTH, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_dct_matrix(n=30):
    k = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(n, dtype=torch.float32)[None, :]
    mat = torch.cos(math.pi * k * (i + 0.5) / n) * math.sqrt(2.0 / n)
    mat[0] /= math.sqrt(2.0)
    return mat


def _zero_init(module):
    for p in module.parameters():
        nn.init.zeros_(p)


def load_e29_shared(model, ckpt_path):
    """Initialize matching parameter shapes from E29 final.pt without overwriting new zero-init blocks."""
    src = torch.load(ckpt_path, weights_only=True)
    dst = model.state_dict()
    loaded = 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v.clone()
            loaded += 1
        elif k.startswith("final."):
            # Also seed MoE experts if present.
            suffix = k[len("final."):]
            for idx in range(4):
                mk = f"experts.{idx}.{suffix}"
                if mk in dst and dst[mk].shape == v.shape:
                    noise = 0.0 if idx == 0 else torch.randn_like(v) * 1e-3
                    dst[mk] = v.clone() + noise
                    loaded += 1
    model.load_state_dict(dst)
    assert loaded > 0
    return model


class BaseTFT(nn.Module):
    """TFT(False) with optional T10 dead-sentiment channel masking."""

    def __init__(self, mask_dead=True):
        super().__init__()
        self.mask_dead = mask_dead
        self.selector = nn.Sequential(nn.Linear(26, 32), nn.ELU(), nn.Linear(32, 26))
        self.embed = nn.Linear(26, WIDTH)
        self.lstm = nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.norm = nn.LayerNorm(WIDTH)
        self.glu = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GLU())
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, 16)
        self.merge = nn.Linear(16, WIDTH)
        self.register_buffer("mask", torch.ones(3, 33, dtype=torch.bool).triu(31))
        dead = torch.zeros(26)
        dead[DEAD_SENTIMENT] = -1e9
        self.register_buffer("dead_mask", dead)
        self.final = Residual()
        self.median = nn.Linear(WIDTH, 1)
        self.widths = nn.Linear(WIDTH, 6)
        self.widths.bias.data.copy_(torch.tensor([-2.0, -1.28, -0.67, 0.67, 1.28, 2.0]))

    @classmethod
    def from_e29(cls, ckpt_path, mask_dead=True):
        net = cls(mask_dead=mask_dead)
        src = torch.load(ckpt_path, weights_only=True)
        remapped = {}
        for k, v in src.items():
            # TFT(False).selector had Softmax at index 3 (parameterless); our selector ends at Linear index 2.
            remapped[k] = v
        net.load_state_dict(remapped, strict=False)
        return net

    def select_weights(self, a, extra_logits=None):
        logits = self.selector(a)
        if extra_logits is not None:
            logits = logits + extra_logits
        if self.mask_dead:
            logits = logits + self.dead_mask
        return logits.softmax(-1)

    def encode_features(self, x):
        a = x[:, :, 1:]
        w = self.select_weights(a)
        return self.embed(26.0 * w * a)

    def attend(self, h):
        d = h[:, 30:]
        q = self.query(d).reshape(-1, 3, 4, 16).transpose(1, 2)
        k = self.key(h).reshape(-1, 33, 4, 16).transpose(1, 2)
        score = (q @ k.transpose(-1, -2)) / 4.0
        attn = score.masked_fill(self.mask, -1e9).softmax(-1).mean(1)
        return d + self.merge(attn @ self.value(h))

    def decode(self, d):
        a = self.final(d)
        m = self.median(a)
        w = self.widths(a)
        return torch.cat([w[:, :, :3], m, w[:, :, 3:]], -1)

    def forward(self, x):
        z = self.encode_features(x)
        h = self.norm(z + self.glu(self.lstm(z)[0]))
        d = self.attend(h)
        return self.decode(d) * SCALE


class CFTCNet(BaseTFT):
    """Refit29 + T10 dead-channel mask + encoder-only CFTC 043602 positioning interaction."""

    def __init__(self, mask_dead=True):
        super().__init__(mask_dead=mask_dead)
        self.cftc_enc = nn.Linear(4, WIDTH)
        self.cftc_gate = nn.Sequential(nn.Linear(WIDTH + 4, WIDTH), nn.ELU(), nn.Linear(WIDTH, WIDTH))
        _zero_init(self.cftc_enc)
        _zero_init(self.cftc_gate[-1])

    def forward(self, x, cftc):
        z = self.encode_features(x)
        z_enc = z[:, :30] + self.cftc_enc(cftc)
        z_all = torch.cat([z_enc, z[:, 30:]], dim=1)
        h = self.norm(z_all + self.glu(self.lstm(z_all)[0]))
        d = self.attend(h)
        c_last = cftc[:, -1:, :].expand(-1, 3, -1)
        d = d + self.cftc_gate(torch.cat([d, c_last], dim=-1))
        return self.decode(d) * SCALE


class DiffScaleNet(BaseTFT):
    """T7 Differential IMHA + T8 static volatility/liquidity context + vol-scaled targets + T10 mask."""

    def __init__(self, mask_dead=True):
        super().__init__(mask_dead=mask_dead)
        self.static_grn = nn.Sequential(nn.Linear(3, WIDTH), nn.ELU(), nn.Linear(WIDTH, WIDTH))
        self.static_sel = nn.Linear(WIDTH, 26)
        self.static_h0 = nn.Linear(WIDTH, WIDTH)
        self.static_c0 = nn.Linear(WIDTH, WIDTH)
        _zero_init(self.static_sel)
        _zero_init(self.static_h0)
        _zero_init(self.static_c0)
        self.lq1 = nn.Parameter(torch.zeros(2, 16))
        self.lk1 = nn.Parameter(torch.zeros(2, 16))
        self.lq2 = nn.Parameter(torch.zeros(2, 16))
        self.lk2 = nn.Parameter(torch.zeros(2, 16))
        self.rms = RMSNorm(WIDTH)

    def encode_and_attend(self, x, static):
        st = self.static_grn(static)
        a = x[:, :, 1:]
        w = self.select_weights(a, self.static_sel(st)[:, None, :])
        z = self.embed(26.0 * w * a)
        h0 = self.static_h0(st).unsqueeze(0)
        c0 = self.static_c0(st).unsqueeze(0)
        h = self.norm(z + self.glu(self.lstm(z, (h0, c0))[0]))
        d = h[:, 30:]
        q = self.query(d).reshape(-1, 3, 4, 16).transpose(1, 2)
        k = self.key(h).reshape(-1, 33, 4, 16).transpose(1, 2)
        q1, q2 = q[:, 0::2], q[:, 1::2]
        k1, k2 = k[:, 0::2], k[:, 1::2]
        a1 = ((q1 @ k1.transpose(-1, -2)) / 4.0).masked_fill(self.mask, -1e9).softmax(-1)
        a2 = ((q2 @ k2.transpose(-1, -2)) / 4.0).masked_fill(self.mask, -1e9).softmax(-1)
        lam = torch.exp((self.lq1 * self.lk1).sum(-1)) - torch.exp((self.lq2 * self.lk2).sum(-1)) + 0.2
        diff_attn = (a1 - lam[None, :, None, None] * a2).mean(1)
        return d + self.rms(self.merge(diff_attn @ self.value(h)))

    def raw_quantiles(self, x, static):
        return self.decode(self.encode_and_attend(x, static)) * SCALE

    def forward(self, x, static, sigma20):
        # sigma20 has shape (N, 1); rescale normalized predictions back to raw log-return scale.
        return self.raw_quantiles(x, static) * (sigma20[:, None, :] / SCALE)


class SpectralSSMNet(BaseTFT):
    """T9a multi-scale causal patch (k=3,7) + DCT-II spectral gate + T10 mask."""

    def __init__(self, mask_dead=True):
        super().__init__(mask_dead=mask_dead)
        self.p3 = nn.Linear(WIDTH * 3, 32)
        self.p7 = nn.Linear(WIDTH * 7, 32)
        self.register_buffer("dct", make_dct_matrix(30))
        self.freq_gate = nn.Parameter(torch.zeros(1, 30, WIDTH))
        self.backbone_gate = nn.Linear(WIDTH * 2, WIDTH)
        _zero_init(self.backbone_gate)

    def temporal_backbone(self, z):
        h_lstm = self.norm(z + self.glu(self.lstm(z)[0]))
        z_enc = z[:, :30]
        p3 = F.elu(self.p3(z_enc[:, -3:, :].reshape(-1, WIDTH * 3)))
        p7 = F.elu(self.p7(z_enc[:, -7:, :].reshape(-1, WIDTH * 7)))
        p_feat = torch.cat([p3, p7], dim=-1)[:, None, :].expand(-1, 3, -1)
        z_freq = torch.matmul(self.dct, z_enc)
        z_spec = torch.matmul(self.dct.t(), z_freq * self.freq_gate.sigmoid())[:, -1:, :].expand(-1, 3, -1)
        d = self.attend(h_lstm)
        return d + self.backbone_gate(torch.cat([p_feat, z_spec], dim=-1))

    def forward(self, x):
        z = self.encode_features(x)
        return self.decode(self.temporal_backbone(z)) * SCALE


class CSMGABlock(nn.Module):
    """Permutation-equivariant O(N*M) cross-sectional demeaning + induced market-guided attention."""

    def __init__(self, dim=WIDTH, num_proto=16):
        super().__init__()
        self.proto = nn.Parameter(torch.randn(3, num_proto, dim) * 0.02)
        self.p_q = nn.Linear(dim, dim)
        self.s_k = nn.Linear(dim, dim)
        self.s_v = nn.Linear(dim, dim)
        self.p_out = nn.Linear(dim, dim)
        self.p_norm = nn.LayerNorm(dim)

        self.s_q = nn.Linear(dim, dim)
        self.p_k = nn.Linear(dim, dim)
        self.p_v = nn.Linear(dim, dim)
        self.cs_out = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, dim))
        self.cs_norm = nn.LayerNorm(dim)
        _zero_init(self.cs_out[-1])

    def forward(self, d):
        # d: (N, 3, 64)
        n = d.size(0)
        d_c = d - d.mean(dim=0, keepdim=True)
        # Prototypes attend across stocks: (3, 4, M, 16) x (3, 4, 16, N)
        qp = self.p_q(self.proto).reshape(3, -1, 4, 16).transpose(1, 2)
        ds = d_c.transpose(0, 1)  # (3, N, 64)
        ks = self.s_k(ds).reshape(3, n, 4, 16).transpose(1, 2)
        vs = self.s_v(ds).reshape(3, n, 4, 16).transpose(1, 2)
        a1 = (qp @ ks.transpose(-1, -2) / 4.0).softmax(-1)
        m = self.p_norm(self.proto + self.p_out((a1 @ vs).transpose(1, 2).reshape(3, -1, WIDTH)))

        # Stocks attend to market prototypes.
        qs = self.s_q(ds).reshape(3, n, 4, 16).transpose(1, 2)
        kp = self.p_k(m).reshape(3, -1, 4, 16).transpose(1, 2)
        vp = self.p_v(m).reshape(3, -1, 4, 16).transpose(1, 2)
        a2 = (qs @ kp.transpose(-1, -2) / 4.0).softmax(-1)
        ctx = (a2 @ vp).transpose(1, 2).reshape(3, n, WIDTH).transpose(0, 1)
        return self.cs_norm(d + self.cs_out(ctx))


class CSMGANet(CFTCNet):
    """T11 cross-sectional induced attention + T10 4-expert top-2 regime MoE + CFTC 043602."""

    def __init__(self, mask_dead=True):
        super().__init__(mask_dead=mask_dead)
        self.csmga = CSMGABlock(WIDTH, num_proto=16)
        self.experts = nn.ModuleList([Residual() for _ in range(4)])
        self.router = nn.Linear(WIDTH + 4 + 4, 4)

    def forward_with_aux(self, x, regime, cftc):
        z = self.encode_features(x)
        z_enc = z[:, :30] + self.cftc_enc(cftc)
        z_all = torch.cat([z_enc, z[:, 30:]], dim=1)
        h = self.norm(z_all + self.glu(self.lstm(z_all)[0]))
        d = self.attend(h)
        c_last = cftc[:, -1:, :].expand(-1, 3, -1)
        d = d + self.cftc_gate(torch.cat([d, c_last], dim=-1))
        d = self.csmga(d)

        reg = regime[:, None, :].expand(-1, 3, -1)
        logits = self.router(torch.cat([d, reg, c_last], dim=-1))
        probs = logits.softmax(-1)
        top_v, top_i = torch.topk(logits, 2, dim=-1)
        top_w = top_v.softmax(-1)
        one_hot = F.one_hot(top_i, 4).to(d.dtype)
        weights = (top_w.unsqueeze(-1) * one_hot).sum(-2)
        stacked = torch.stack([exp(d) for exp in self.experts], dim=-2)
        a = (stacked * weights.unsqueeze(-1)).sum(-2)
        m = self.median(a)
        w = self.widths(a)
        q = torch.cat([w[:, :, :3], m, w[:, :, 3:]], -1) * SCALE

        active = (weights > 0).to(d.dtype)
        frac = active.mean((0, 1)) / 2.0
        bal_loss = 4.0 * (frac * probs.mean((0, 1))).sum()
        return q, bal_loss

    def forward(self, x, regime, cftc):
        return self.forward_with_aux(x, regime, cftc)[0]


class CombinedNextGenNet(nn.Module):
    """Configurable NextGen combination selected from 2025 validation winners."""

    def __init__(self, use_diff=True, use_static=True, use_vol_scale=True, use_ssm=False, use_csmga=True, use_moe=True, use_cftc=True):
        super().__init__()
        self.use_diff = use_diff
        self.use_static = use_static
        self.use_vol_scale = use_vol_scale
        self.use_ssm = use_ssm
        self.use_csmga = use_csmga
        self.use_moe = use_moe
        self.use_cftc = use_cftc

        self.selector = nn.Sequential(nn.Linear(26, 32), nn.ELU(), nn.Linear(32, 26))
        self.embed = nn.Linear(26, WIDTH)
        self.lstm = nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.norm = nn.LayerNorm(WIDTH)
        self.glu = nn.Sequential(nn.Linear(WIDTH, WIDTH * 2), nn.GLU())
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, 16)
        self.merge = nn.Linear(16, WIDTH)
        self.register_buffer("mask", torch.ones(3, 33, dtype=torch.bool).triu(31))
        dead = torch.zeros(26)
        dead[DEAD_SENTIMENT] = -1e9
        self.register_buffer("dead_mask", dead)

        if use_static:
            self.static_grn = nn.Sequential(nn.Linear(3, WIDTH), nn.ELU(), nn.Linear(WIDTH, WIDTH))
            self.static_sel = nn.Linear(WIDTH, 26)
            self.static_h0 = nn.Linear(WIDTH, WIDTH)
            self.static_c0 = nn.Linear(WIDTH, WIDTH)
            _zero_init(self.static_sel)
            _zero_init(self.static_h0)
            _zero_init(self.static_c0)
        if use_cftc:
            self.cftc_enc = nn.Linear(4, WIDTH)
            self.cftc_gate = nn.Sequential(nn.Linear(WIDTH + 4, WIDTH), nn.ELU(), nn.Linear(WIDTH, WIDTH))
            _zero_init(self.cftc_enc)
            _zero_init(self.cftc_gate[-1])
        if use_diff:
            self.lq1 = nn.Parameter(torch.zeros(2, 16))
            self.lk1 = nn.Parameter(torch.zeros(2, 16))
            self.lq2 = nn.Parameter(torch.zeros(2, 16))
            self.lk2 = nn.Parameter(torch.zeros(2, 16))
            self.rms = RMSNorm(WIDTH)
        if use_ssm:
            self.p3 = nn.Linear(WIDTH * 3, 32)
            self.p7 = nn.Linear(WIDTH * 7, 32)
            self.register_buffer("dct", make_dct_matrix(30))
            self.freq_gate = nn.Parameter(torch.zeros(1, 30, WIDTH))
            self.backbone_gate = nn.Linear(WIDTH * 2, WIDTH)
            _zero_init(self.backbone_gate)
        if use_csmga:
            self.csmga = CSMGABlock(WIDTH, num_proto=16)
        if use_moe:
            self.experts = nn.ModuleList([Residual() for _ in range(4)])
            self.router = nn.Linear(WIDTH + 4 + (4 if use_cftc else 0), 4)
        else:
            self.final = Residual()
        self.median = nn.Linear(WIDTH, 1)
        self.widths = nn.Linear(WIDTH, 6)
        self.widths.bias.data.copy_(torch.tensor([-2.0, -1.28, -0.67, 0.67, 1.28, 2.0]))

    def forward_with_aux(self, x, static, sigma20, regime, cftc):
        a = x[:, :, 1:]
        logits = self.selector(a) + self.dead_mask
        if self.use_static:
            st = self.static_grn(static)
            logits = logits + self.static_sel(st)[:, None, :]
        z = self.embed(26.0 * logits.softmax(-1) * a)
        if self.use_cftc:
            z = torch.cat([z[:, :30] + self.cftc_enc(cftc), z[:, 30:]], dim=1)
        if self.use_static:
            h_seq, _ = self.lstm(z, (self.static_h0(st).unsqueeze(0), self.static_c0(st).unsqueeze(0)))
        else:
            h_seq, _ = self.lstm(z)
        h = self.norm(z + self.glu(h_seq))
        d = h[:, 30:]
        q = self.query(d).reshape(-1, 3, 4, 16).transpose(1, 2)
        k = self.key(h).reshape(-1, 33, 4, 16).transpose(1, 2)
        if self.use_diff:
            a1 = ((q[:, 0::2] @ k[:, 0::2].transpose(-1, -2)) / 4.0).masked_fill(self.mask, -1e9).softmax(-1)
            a2 = ((q[:, 1::2] @ k[:, 1::2].transpose(-1, -2)) / 4.0).masked_fill(self.mask, -1e9).softmax(-1)
            lam = torch.exp((self.lq1 * self.lk1).sum(-1)) - torch.exp((self.lq2 * self.lk2).sum(-1)) + 0.2
            d = d + self.rms(self.merge((a1 - lam[None, :, None, None] * a2).mean(1) @ self.value(h)))
        else:
            attn = ((q @ k.transpose(-1, -2)) / 4.0).masked_fill(self.mask, -1e9).softmax(-1).mean(1)
            d = d + self.merge(attn @ self.value(h))
        if self.use_ssm:
            z_enc = z[:, :30]
            p3 = F.elu(self.p3(z_enc[:, -3:, :].reshape(-1, WIDTH * 3)))
            p7 = F.elu(self.p7(z_enc[:, -7:, :].reshape(-1, WIDTH * 7)))
            p_feat = torch.cat([p3, p7], dim=-1)[:, None, :].expand(-1, 3, -1)
            z_freq = torch.matmul(self.dct, z_enc)
            z_spec = torch.matmul(self.dct.t(), z_freq * self.freq_gate.sigmoid())[:, -1:, :].expand(-1, 3, -1)
            d = d + self.backbone_gate(torch.cat([p_feat, z_spec], dim=-1))
        if self.use_cftc:
            c_last = cftc[:, -1:, :].expand(-1, 3, -1)
            d = d + self.cftc_gate(torch.cat([d, c_last], dim=-1))
        if self.use_csmga:
            d = self.csmga(d)

        bal_loss = d.sum() * 0.0
        if self.use_moe:
            reg = regime[:, None, :].expand(-1, 3, -1)
            parts = [d, reg] + ([cftc[:, -1:, :].expand(-1, 3, -1)] if self.use_cftc else [])
            logits = self.router(torch.cat(parts, dim=-1))
            probs = logits.softmax(-1)
            top_v, top_i = torch.topk(logits, 2, dim=-1)
            weights = (top_v.softmax(-1).unsqueeze(-1) * F.one_hot(top_i, 4).to(d.dtype)).sum(-2)
            a_dec = (torch.stack([exp(d) for exp in self.experts], dim=-2) * weights.unsqueeze(-1)).sum(-2)
            bal_loss = 4.0 * ((weights > 0).to(d.dtype).mean((0, 1)) / 2.0 * probs.mean((0, 1))).sum()
        else:
            a_dec = self.final(d)
        m = self.median(a_dec)
        w = self.widths(a_dec)
        q_out = torch.cat([w[:, :, :3], m, w[:, :, 3:]], -1)
        if self.use_vol_scale:
            q_out = q_out * sigma20[:, None, :]
        else:
            q_out = q_out * SCALE
        return q_out, bal_loss

    def forward(self, x, static, sigma20, regime, cftc):
        return self.forward_with_aux(x, static, sigma20, regime, cftc)[0]


def tail_pinball(q, y, scale=SCALE):
    """Tail-weighted quantile pinball loss normalized by scale (scalar or per-row tensor)."""
    if torch.is_tensor(scale):
        s = scale[:, None, None]
    else:
        s = scale
    err = (y.unsqueeze(-1) - q) / s
    pb = torch.maximum(LEVELS * err, (LEVELS - 1.0) * err)
    return (pb * TAIL_WEIGHTS).mean()


def differentiable_listnet_and_portfolio(q, beta, r):
    """T12a symmetric ListNet + T12b smooth beta-neutral top/bottom quintile return proxy."""
    sigma_hat = ((q[:, 2, 6] - q[:, 2, 0]) / 4.107497821263645).clamp_min(1e-4)
    score = risk_score(q[:, 2, 3], beta, sigma_hat)
    sz = (score - score.mean()) / score.std(unbiased=False).clamp_min(1e-6)
    rz = (r - r.mean()) / r.std(unbiased=False).clamp_min(1e-6)

    p_long = (rz / 0.5).softmax(0)
    p_short = (-rz / 0.5).softmax(0)
    l_list = -0.5 * ((p_long * F.log_softmax(sz, 0)).sum() + (p_short * F.log_softmax(-sz, 0)).sum())

    # Smooth isolation of top/bottom fifth (|z| > ~0.8416 normal quantile) with exact zero beta.
    w_raw = torch.sigmoid(5.0 * (sz - 0.84)) - torch.sigmoid(5.0 * (-0.84 - sz))
    bc = beta - beta.mean()
    w_neut = w_raw - bc * (w_raw @ bc) / bc.square().sum().clamp_min(1e-9)
    w_norm = w_neut / w_neut.abs().sum().clamp_min(1e-6)
    day_ret = (w_norm * r).sum()
    return l_list, day_ret


def aci_glcp_apply(q_days, y_days, gamma=0.01, c_cal=None, bins=4):
    """Causal 3-session-delayed Gate-Localized Adaptive Conformal Inference (ACI-GLCP, T13).

    Partitions each cross-section by predicted width quartiles (bins=4) so uncertainty
    calibration adapts locally across volatility tiers without lookahead.
    """
    n_days = len(q_days)
    if c_cal is None:
        raw_sig, raw_res = [], []
        for q, y in zip(q_days, y_days):
            ok = np.isfinite(y[:, 2])
            if ok.any():
                raw_sig.append(((q[ok, 2, 6] - q[ok, 2, 0]) / 4.107497821263645).clip(1e-4))
                raw_res.append(y[ok, 2] - q[ok, 2, 3])
        c_cal = float(np.clip(np.median(np.abs(np.concatenate(raw_res)) / np.concatenate(raw_sig)) / 0.67448975, 0.5, 3.0))

    alpha80 = [0.20] * bins
    alpha96 = [0.04] * bins
    buf80 = [[] for _ in range(bins)]
    buf96 = [[] for _ in range(bins)]
    out = []

    def bin_edges(w):
        qs = np.quantile(w, np.linspace(0, 1, bins + 1))
        qs[0], qs[-1] = -np.inf, np.inf
        return np.searchsorted(qs[1:-1], w, side="right")

    for t in range(n_days):
        if t >= 3:
            qt, yt = q_days[t - 3], y_days[t - 3]
            ok = np.isfinite(yt[:, 2])
            if ok.any():
                y3 = yt[ok, 2]
                w80 = np.maximum(qt[ok, 2, 5] - qt[ok, 2, 1], 1e-4)
                w96 = np.maximum(qt[ok, 2, 6] - qt[ok, 2, 0], 1e-4)
                e80 = np.maximum(qt[ok, 2, 1] - y3, y3 - qt[ok, 2, 5]) / w80
                e96 = np.maximum(qt[ok, 2, 0] - y3, y3 - qt[ok, 2, 6]) / w96
                b_idx = bin_edges(w96)
                for b in range(bins):
                    m = b_idx == b
                    if not m.any():
                        continue
                    s80 = float(np.quantile(np.concatenate(buf80[b][-20:] + [e80[m]]), np.clip(1.0 - alpha80[b], 0.05, 0.995))) if buf80[b] else 0.0
                    s96 = float(np.quantile(np.concatenate(buf96[b][-20:] + [e96[m]]), np.clip(1.0 - alpha96[b], 0.05, 0.995))) if buf96[b] else 0.0
                    alpha80[b] = float(np.clip(alpha80[b] + gamma * (0.20 - float((e80[m] > s80).mean())), 0.01, 0.50))
                    alpha96[b] = float(np.clip(alpha96[b] + gamma * (0.04 - float((e96[m] > s96).mean())), 0.005, 0.25))
                    buf80[b].append(e80[m])
                    buf96[b].append(e96[m])

        q_cur = q_days[t].copy()
        w80_cur = np.maximum(q_cur[:, :, 5] - q_cur[:, :, 1], 1e-4)
        w96_cur = np.maximum(q_cur[:, :, 6] - q_cur[:, :, 0], 1e-4)
        b_cur = bin_edges(w96_cur[:, 2])
        for b in range(bins):
            if not buf80[b]:
                continue
            m = b_cur == b
            if not m.any():
                continue
            mult80 = float(np.quantile(np.concatenate(buf80[b][-20:]), np.clip(1.0 - alpha80[b], 0.05, 0.995)))
            mult96 = float(np.quantile(np.concatenate(buf96[b][-20:]), np.clip(1.0 - alpha96[b], 0.05, 0.995)))
            q_cur[m, :, 1] -= mult80 * w80_cur[m]
            q_cur[m, :, 5] += mult80 * w80_cur[m]
            q_cur[m, :, 0] -= mult96 * w96_cur[m]
            q_cur[m, :, 6] += mult96 * w96_cur[m]
        q_cur = np.sort(q_cur, axis=-1)
        med = q_cur[:, :, 3:4]
        q_cur[:, :, 0:1] = med - c_cal * (med - q_cur[:, :, 0:1])
        q_cur[:, :, 6:7] = med + c_cal * (q_cur[:, :, 6:7] - med)
        out.append(np.sort(q_cur, axis=-1).astype(np.float32))
    return out, c_cal
