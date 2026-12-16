"""Compact TFT reconstruction and a frozen-width, one-step policy."""
import torch
from torch import nn
from torch.nn import functional as F

LEVELS = torch.tensor([.02, .10, .25, .50, .75, .90, .98])
WIDTH = 64


def pinball(q, y):
    error = y.unsqueeze(-1)-q
    return torch.maximum(LEVELS*error, (LEVELS-1)*error)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ELU(), nn.Dropout(.1),
                                  nn.Linear(WIDTH, 2*WIDTH), nn.GLU())
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        return self.norm(x+self.path(x))


class TFT(nn.Module):
    """Shared scalar feature projection, grouped soft selection, causal recurrent attention."""
    def __init__(self, ordered):
        super().__init__()
        self.ordered = ordered
        self.selector = nn.Sequential(nn.Linear(26, 32), nn.ELU(), nn.Linear(32, 26), nn.Softmax(-1))
        self.embed = nn.Linear(26, WIDTH)
        self.lstm = nn.LSTM(WIDTH, WIDTH, batch_first=True)
        self.norm = nn.LayerNorm(WIDTH)
        self.glu = nn.Sequential(nn.Linear(WIDTH, WIDTH*2), nn.GLU())
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, 16)
        self.merge = nn.Linear(16, WIDTH)
        self.register_buffer('mask', torch.ones(3, 33, dtype=torch.bool).triu(31))
        self.final = Residual()
        self.median = nn.Linear(WIDTH, 1)
        self.widths = nn.Linear(WIDTH, 6)
        if ordered:
            self.convs = nn.ModuleList(nn.Conv1d(WIDTH, WIDTH, 3, dilation=d) for d in (1,2,4))
            self.gate = nn.Linear(WIDTH*2, WIDTH)
        else:
            self.widths.bias.data.copy_(torch.tensor([-2., -1.28, -.67, .67, 1.28, 2.]))

    def encode(self, x):
        # Sector and length are constant. No fitted static information is available.
        a = x[:, :, 1:]
        z = self.embed(26*self.selector(a)*a)
        h = self.norm(z+self.glu(self.lstm(z)[0]))
        d = h[:, 30:]
        query = self.query(d).reshape(-1, 3, 4, 16).transpose(1, 2)
        key = self.key(h).reshape(-1, 33, 4, 16).transpose(1, 2)
        score = (query @ key.transpose(-1, -2))/4
        attn = score.masked_fill(self.mask, -1e9).softmax(-1).mean(1)
        d = d+self.merge(attn @ self.value(h))
        gate = None
        if self.ordered:
            u = z[:, :30].transpose(1, 2)
            for conv, dil in zip(self.convs, (1,2,4)):
                u = u+F.elu(conv(F.pad(u, (2*dil, 0))))
            branch = u[:, :, -1:].transpose(1, 2).expand_as(d)
            gate = self.gate(torch.cat([d, branch], -1)).sigmoid()
            d = d+gate*branch
        return d, gate

    def decode(self, h):
        a = self.final(h)
        m = self.median(a)
        w = self.widths(a)
        if self.ordered:
            left, right = F.softplus(w).chunk(2, -1)
            return torch.cat([m-left.cumsum(-1).flip(-1), m, m+right.cumsum(-1)], -1)
        return torch.cat([w[:, :, :3], m, w[:, :, 3:]], -1)

    def forward(self, x):
        return self.decode(self.encode(x)[0])


def sigma(q):
    return ((q[..., 6]-q[..., 0])/4.107497821263645).clamp_min(1e-4)


def translate(ref, mean):
    diff = mean-ref[:, :, 3]
    s = sigma(ref[:, 2])
    shift = torch.cat((diff[:, :2], (s*torch.tanh(diff[:, 2]/s))[:, None]), 1)
    return ref+shift[:, :, None]


def pair_loss(m, r, lengths):
    losses = []
    for pred, target in zip(m.split(lengths), r.split(lengths)):
        i, j = torch.where(target[:, None] > target[None, :])
        if len(i):
            losses.append(F.softplus(pred[j]-pred[i]).mean())
    return torch.stack(losses).mean() if losses else m.sum()*0


def risk_score(m, beta, vol):
    b = beta-beta.mean()
    centered = m-m.mean(-1, keepdim=True)
    return (centered-(centered*b).sum(-1, keepdim=True)*b/b.square().sum().clamp_min(1e-9))/vol


def ranks(x):
    # Average ties, scaled to [-1, 1] as in alpha.rs.
    return torch.sign(x[..., :, None]-x[..., None, :]).sum(-1)/(x.shape[-1]-1)


def weights(rank):
    n = rank.shape[-1]
    k = n//5
    order = rank.argsort(dim=-1, stable=True)
    w = torch.zeros_like(rank)
    return w.scatter(-1, order[..., :k], -1/k).scatter(-1, order[..., -k:], 1/k)


@torch.no_grad()
def rollout(mean, ref, y, residual, beta, prev, exits, lengths, floor):
    """Eight detached joint draws per date. All entries are in log-return units."""
    m0 = ref[:, 2, 3]
    s = sigma(ref[:, 2])
    latent = mean+.25*s*torch.randn(8, len(mean))
    shift = s*torch.tanh((latent-m0)/s)
    q = ref[None, :, 2]+shift[:, :, None]
    losses = pinball(q, y[:, 2]).mean(-1)
    components = []
    start = 0
    for count in lengths:
        sl = slice(start, start+count)
        pred = ranks(risk_score(q[:, sl, 3], beta[sl], s[sl]))
        actual = ranks(residual[sl])
        ic = F.cosine_similarity(pred, actual[None], dim=-1)
        w = weights(pred)
        spread = (w*residual[sl]).sum(-1)*10000
        turnover = .5*((w-prev[sl]).abs().sum(-1)+exits[start])
        loss = losses[:, sl].mean(-1)/floor
        reward = ic+.5*((spread-5*turnover)/100).clamp(-3, 3)-.25*loss
        if count < 10 or not actual.any() or not pred.any(-1).all():
            reward.zero_()
        components.append(torch.stack([reward, ic, spread, turnover, loss], 1))
        start += count
    stats = torch.stack(components)
    reward = stats[:, :, 0]
    std = reward.std(1, unbiased=False)
    keep = std > 1e-8
    adv = (reward-reward.mean(1, keepdim=True))/std[:, None].clamp_min(1e-8)
    return latent, adv, keep, torch.cat([stats.mean((0, 1)), std.mean().view(1), (~keep).sum().view(1)])


def policy_loss(mean, old, std, latent, adv, keep, lengths):
    log_ratio = .5*(((latent-old)/std).square()-((latent-mean)/std).square())
    ratio = log_ratio.exp()
    pieces = []
    for a, ok, prob in zip(adv, keep, ratio.split(lengths, 1)):
        if ok:
            pieces.append(torch.minimum(prob*a[:, None], prob.clamp(.8, 1.2)*a[:, None]).mean())
    return -torch.stack(pieces).mean() if pieces else mean.sum()*0
