"""Export each head with its frozen encoder and independently check development tensors."""
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch

from .wide_data import ARMS,BASE,OUT,digest,log
from .wide_control import entries,checked,location
from .wide_fit import FIELDS,network,SCALE
from .tft_model import translate


def test_panel(with_states=False):
    fields=(*FIELDS,"h") if with_states else FIELDS
    parts=[]
    for e in sorted((r for r in entries() if "shard" in r and r["sha256"]),key=lambda r:r["shard"]):
        path=OUT/"cache"/f'{e["shard"]:03d}.npz'
        checked(path,e["sha256"])
        with np.load(path) as a:
            mask=a["day"]>=1896
            row={k:a[k][mask] for k in fields}
            if with_states:
                # Full first, middle and final cross sections plus a deterministic daily sample.
                take=np.isin(row["day"],[1896,1951,2006])|(np.arange(mask.sum())%80==0)
                row["verify"]=take
                row["x"]=a["test_x"][take]
            parts.append(row)
    d={k:np.concatenate([row[k] for row in parts]) for k in parts[0]}
    assert len(d["day"])==427179 and set(d["day"])==set(range(1896,2007))
    return d


class Export(torch.nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.model=network(BASE/"best.pt" if arm=="T217" else location(arm)/"best.pt")
        self.reference=None if arm in ("Core","Wide","T217") else network(location("Wide")/"best.pt")

    def decode(self,h):
        if self.reference is None:
            return self.model.decode(h)*SCALE
        m=self.model.median(self.model.final(h)).squeeze(-1)*SCALE
        return translate(self.reference.decode(h)*SCALE,m)

    def forward(self,x):
        return self.decode(self.model.encode(x)[0])


def reversals(a,b,day):
    count=0
    for t in np.unique(day):
        j=day==t
        # Check every ordered pair separated by more than the tie tolerance.
        order=np.argsort(a[j])
        x,y=a[j][order],b[j][order]
        previous=np.searchsorted(x.astype(float),x.astype(float)-1e-7,side="left")-1
        count+=int(((previous>=0)&(np.maximum.accumulate(y)[previous]>=y)).sum())
    return count


@torch.no_grad()
def export(arm,d):
    folder=OUT/"exports"/arm
    folder.mkdir(parents=True,exist_ok=True)
    net=Export(arm).eval()
    path=BASE/"candidate.onnx" if arm=="T217" else folder/"candidate.onnx"
    x=d["x"]
    if not path.exists():
        torch.onnx.export(net,torch.from_numpy(x[:1]),str(path),opset_version=17,dynamo=False,
                          input_names=["x"],output_names=["log_return"],
                          dynamic_axes={"x":{0:"n"},"log_return":{0:"n"}})
    onnx.checker.check_model(str(path),full_check=True)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    session=ort.InferenceSession(str(path),opt,providers=["CPUExecutionProvider"])
    q=torch.cat([net.decode(h) for h in torch.from_numpy(d["h"]).split(2048)]).numpy()
    assert q.shape==(len(d["day"]),3,7) and np.isfinite(q).all() and (np.exp(q)>0).all()
    with np.load(OUT/"prefix.npz") as p:
        idx=np.flatnonzero(d["day"]==1896)
        np.testing.assert_array_equal(d["ticker"][idx],p["ticker"])
        pred=torch.cat([net(z) for z in torch.from_numpy(p["x"]).split(512)]).numpy()
        prefix=float(np.max(abs(pred-q[idx])))
    actual=np.concatenate([session.run(None,{"x":x[i:i+512]})[0] for i in range(0,len(x),512)])
    target=q[d["verify"]]
    err=float(np.max(abs(target-actual)))
    flips=reversals(target[:,2,3],actual[:,2,3],d["day"][d["verify"]])
    np.save(folder/"q.npy",q)
    metrics=dict(rows=len(x),max_log_error=err,rank_flips=flips,prefix_error=prefix,
                 onnx_sha256=digest(path),forecasts_sha256=digest(folder/"q.npy"),
                 crossed=int((np.diff(q,axis=-1)<0).any((1,2)).sum()))
    metrics["passed"]=bool(err<=1e-5 and not flips and prefix<=1e-5)
    (folder/"verification.json").write_text(json.dumps(metrics,indent=2))
    log(phase="export",arm=arm,worker=digest(Path(__file__)),**metrics)
    print(arm,len(x),err,flips,prefix,metrics["crossed"],flush=True)


def main():
    torch.set_num_threads(1)
    d=test_panel(True)
    for arm in ARMS[2:]:
        export(arm,d)


if __name__=="__main__":
    main()
