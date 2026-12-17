"""One full pass, same-date mini-batches, all parameters trainable."""
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from .rank_data import OUT, CACHE, DESIGN, START, SEEDS, ledger, parent, checked, digest
from .wide_fit import SCALE, network
from .wide_policy import pair_loss
from .tft_model import pinball
from .tft_train import validate


def load_day(t,info):
    p=CACHE/f"{t}.npz"
    checked(p,info["batches"][str(t)])
    with np.load(p) as data:
        return tuple(torch.from_numpy(data[k]) for k in ("x","y","r"))


def hashes(net):
    return {k:hashlib.sha256(b"".join(p.detach().numpy().tobytes()
            for p in layer.parameters())).hexdigest() for k,layer in net.named_children()}


def step(net,opt,batch):
    x,y,r=batch
    # One date contributes one gradient. Randomize issuer order before local pairing.
    order=torch.randperm(len(x))
    opt.zero_grad(set_to_none=True)
    losses=np.zeros(2)
    for j in order.chunk((len(x)+511)//512):
        q=net(x[j])
        pb=pinball(q,y[j]/SCALE).mean()
        rank=pair_loss(q[:,2,3],r[j])
        frac=len(j)/len(x)
        ((pb+.1*rank)*frac).backward()
        losses+=np.array([pb.item()*SCALE,rank.item()])*frac
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return [*losses,norm.item()]


@torch.no_grad()
def validation(net,info,days):
    net.eval()
    preds,labels=[],[]
    for day in days:
        x,y,_=load_day(day,info)
        preds.extend(net(b)*SCALE for b in x.split(512))
        labels.append(y)
    net.train()
    return validate(torch.cat(preds),torch.cat(labels))


def train(seed,folder):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    info=json.loads((OUT/"inputs.json").read_bytes())
    checked(DESIGN,info["design"])
    net=network(parent(START)).requires_grad_(True).train()
    before=hashes(net)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-5)
    dates=np.random.default_rng(seed).permutation(info["train"]["days"])
    val=info["val"]["days"]
    monitor=val[::10]
    rows=0
    curves=[]
    losses=[]
    for n,t in enumerate(dates,1):
        batch=load_day(t,info)
        losses.append(step(net,opt,batch))
        rows+=len(batch[0])
        if n%50==0 or n==len(dates) or n==1:
            pb,rank,norm=np.mean(losses,axis=0)
            stats=validation(net,info,monitor)
            row=dict(step=n,rows=rows,train_pinball_bp=pb*1e4,train_rank=rank,gradient_norm=norm,
                     monitor_pinball_bp=stats["pinball"]*1e4,elapsed=time.monotonic()-start)
            curves.append(row)
            with (folder/"curves.jsonl").open("a") as f:
                print(json.dumps(row,allow_nan=False),file=f)
            print(seed,n,rows,round(row["elapsed"],1),round(row["monitor_pinball_bp"],4),flush=True)
            losses=[]
    assert rows==info["train"]["rows"] and sorted(dates)==info["train"]["days"]
    after=hashes(net)
    assert all(before[k]!=after[k] for k in before)
    torch.save(net.state_dict(),folder/"final.pt")
    result=dict(seed=seed,epoch=1,rows=rows,steps=len(dates),initial=before,final=after,
        parameters=sum(p.numel() for p in net.parameters() if p.requires_grad),
        validation=validation(net,info,val),seconds=time.monotonic()-start,checkpoint=digest(folder/"final.pt"))
    (folder/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


def attempt(arm):
    events=[json.loads(line) for line in (OUT/"ledger.jsonl").read_text().splitlines()]
    starts=[e for e in events if e.get("status")=="started"]
    if len(starts)>=8 or any(e.get("arm")==arm and e.get("status")=="finished" for e in events):
        raise ValueError("Trial cap or duplicate")
    prior=sum(e["arm"]==arm for e in starts)
    folder=OUT/(arm if not prior else f"{arm}-retry{prior}")
    folder.mkdir()
    record=dict(phase="trial",arm=arm,seed=int(arm[1:]) if arm.startswith("E") else (None if arm=="V3" else 17),
                run_id=hashlib.sha256((digest(DESIGN)+folder.name).encode()).hexdigest()[:10],
                folder=folder.name,trial_count=len(starts)+1,remaining=7-len(starts),
                design=digest(DESIGN),inputs=digest(OUT/"inputs.json"),
                worker={p.name:digest(p) for p in [*Path("deepgreen").glob("rank_*.py"),
                    Path("deepgreen/wide_policy.py"),Path("deepgreen/tft_model.py"),START]})
    ledger(**record,status="started")
    return folder,record


def main():
    failures=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs={}
        for seed in SEEDS:
            folder,record=attempt(f"E{seed}")
            jobs[pool.submit(train,seed,folder)]=record
        for job in as_completed(jobs):
            rec=jobs[job]
            try:
                result=job.result()
                ledger(**rec,status="finished",checkpoint=result["checkpoint"],seconds=result["seconds"])
            except Exception as e:
                ledger(**rec,status="failed",failure=repr(e))
                failures.append(e)
    if failures:
        raise failures[0]


if __name__=="__main__":
    main()
