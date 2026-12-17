"""Paired contextual-bandit experiments on the Wide forecast head."""
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .wide_data import OUT, ARMS
from .wide_control import trial, location
from .wide_fit import panel, split_days, network, SCALE, SEED, epoch_log
from .tft_model import translate, sigma, risk_score, weights, pinball
from .tft_train import update, validate


def ranks(x):
    """Average ranks on [-1,1], O(n log n) rather than an issuer-by-issuer square."""
    ordered=x.sort(dim=-1).values
    left=torch.searchsorted(ordered,x.contiguous())
    right=torch.searchsorted(ordered,x.contiguous(),right=True)
    return (left+right-x.size(-1)).to(x.dtype)/(x.size(-1)-1)


def entropy_weights(reward,limit=.5):
    # Solve the empirical relative-entropy constraint on a uniform proposal.
    advantage=reward.double()-reward.max().double()
    low,high=0.,1.
    def dist(a):
        return (a*advantage).softmax(0)
    def kl(w):
        return torch.special.xlogy(w,w*len(w)).sum().item()
    while kl(dist(high))<limit and high<1e10:
        high*=2
    for _ in range(30):
        mid=(low+high)/2
        if kl(dist(mid))<=limit:
            low=mid
        else:
            high=mid
    return dist(low).to(reward.dtype)


def advantage(arm,reward):
    if arm=="GRPO":
        return (reward-reward.mean())/reward.std(unbiased=False).clamp_min(1e-8)
    if arm=="RLOO":
        return reward-(reward.sum()-reward)/(len(reward)-1)
    if arm=="REPS":
        return entropy_weights(reward)
    raise ValueError(arm)


def surrogate(arm,mu,old,std,latent,adv):
    nll=.5*((latent-mu)/std).square()
    if arm=="REPS":
        return adv @ nll.mean(-1)
    ratio=(.5*((latent-old)/std).square()-nll).exp()
    term=ratio*adv[:,None]
    if arm=="GRPO":
        term=torch.minimum(term,ratio.clamp(.8,1.2)*adv[:,None])
    return -term.mean()


@torch.no_grad()
def draw(arm,old,ref,beta,r,y,previous,exits,denom):
    s=sigma(ref)
    latent=old+.25*s*torch.randn(8,len(old))
    q=ref[None]+(s*torch.tanh((latent-ref[:,3])/s))[:,:,None]
    pred=ranks(risk_score(q[:,:,3],beta,s))
    realized=ranks(r)
    if not realized.any() or not pred.any(-1).all():
        return None
    ic=F.cosine_similarity(pred,realized[None],dim=1)
    book=weights(pred)
    spread=(book*r).sum(-1)*1e4
    turn=.5*((book-previous).abs().sum(-1)+exits)
    relative=pinball(q,y).mean((1,2))/denom
    reward=ic+.5*((spread-5*turn)/100).clamp(-3,3)-.25*relative
    sd=reward.std(unbiased=False)
    if sd<=1e-8:
        return None
    stats=dict(reward=reward.mean().item(),reward_sd=sd.item(),reward_ic=ic.mean().item(),
               reward_spread_bp=spread.mean().item(),reward_turnover=turn.mean().item(),
               relative_pinball=relative.mean().item())
    return latent,advantage(arm,reward),stats


def cached(d,masks):
    base=network(location("Wide")/"best.pt")
    train=split_days(d,masks["policy"])
    val=split_days(d,masks["val"])
    assert d["day"][train[-1][-1]]+3<d["day"][val[0][0]]
    assert d["day"][val[-1][-1]]+3<d["day"][masks["test"]].min()
    prev={}
    sets=[]
    for dates in (train,val):
        rows=[]
        for j in dates:
            h=d["h"][j]
            ref=base.decode(h)*SCALE
            beta=torch.tensor(d["beta"][j],dtype=torch.float32)
            y=torch.tensor(d["y"][j],dtype=torch.float32)
            r=torch.tensor(d["residual"][j],dtype=torch.float32)
            ids=d["issuer"][j]
            past=torch.tensor([prev.get(s,0.) for s in ids])
            exits=sum(abs(prev[k]) for k in prev.keys()-set(ids))
            score=risk_score(ref[:,2,3],beta,sigma(ref[:,2]))
            prev=dict(zip(ids,weights(ranks(score)).tolist()))
            rows.append((h,ref,y,beta,r,past,exits))
        sets.append(rows)
        prev={}
    return sets


def median(model,h):
    return model.median(model.final(h)).squeeze(-1)*SCALE


def divergence(mu,ref):
    return .5*((mu-ref[:,2,3])/(.25*sigma(ref[:,2]))).square()


@torch.no_grad()
def assess(model,dates,validation=True):
    forecasts,truth,kl=[],[],[]
    for h,ref,y,*_ in dates:
        m=median(model,h)
        kl.append(divergence(m[:,2],ref))
        if validation:
            forecasts.append(translate(ref,m))
            truth.append(y)
    results=validate(torch.cat(forecasts),torch.cat(truth)) if validation else {}
    results["kl"]=torch.cat(kl).mean().item()
    return results


def pair_loss(m,target):
    j=torch.randperm(len(m))
    sign=(target-target[j]).sign()
    ok=sign!=0
    return F.softplus(-sign[ok]*(m[ok]-m[j[ok]])).mean() if ok.any() else m.sum()*0


def run(arm,train,val):
    base=location("Wide")/"best.pt"
    with trial(arm,__file__,[base,Path("deepgreen/wide_fit.py")]) as (folder,info):
        torch.manual_seed(SEED)
        model=network(base)
        model.final.requires_grad_(True)
        model.median.requires_grad_(True)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5)
        floor=torch.cat([pinball(ref[:,2],y[:,2]) for _,ref,y,*_ in train]).mean().clamp_min(1e-8)
        start_val=assess(model,val)
        info.update(epoch=0,rows=sum(len(t[0]) for t in train),train_days=len(train),
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    start_val=start_val,frozen_pinball=floor.item())
        torch.save(model.state_dict(),folder/"best.pt")
        best=math.inf
        for epoch in range(1,6):
            start=time.monotonic()
            stats,losses,pbs=[],[],[]
            skipped=0
            for k in np.random.default_rng(SEED+1000*epoch).permutation(len(train)):
                h,ref,y,beta,r,past,exits=train[k]
                rl=arm in ("RLOO","GRPO","REPS")
                if rl:
                    old=median(model,h)[:,2].detach()
                    sample=draw(arm,old,ref[:,2],beta,r,y[:,2],past,exits,floor)
                    if sample is None:
                        skipped+=1
                        continue
                    latent,adv,summary=sample
                    stats.append(summary)
                    std=.25*sigma(ref[:,2])
                for _ in range(2):
                    mu=median(model,h)
                    q=translate(ref,mu)
                    pb=pinball(q,y).mean()
                    pbs.append(pb.item())
                    loss=pb/SCALE
                    if rl:
                        pg=surrogate(arm,mu[:,2],old,std,latent,adv)
                        loss=pg+.05*divergence(mu[:,2],ref).mean()+.1*loss
                    elif arm=="Rank":
                        loss=loss+.1*pair_loss(q[:,2,3]/SCALE,r)
                    update(model,opt,loss)
                    losses.append(loss.item())
            metrics=assess(model,val)
            metrics["val_kl"]=metrics.pop("kl")
            metrics.update(assess(model,train,False))
            row=dict(epoch=epoch,train_loss=float(np.mean(losses)),train_pinball=float(np.mean(pbs)),
                     elapsed=time.monotonic()-start,skipped=skipped,updates=len(losses),**metrics)
            if stats:
                row.update({k:float(np.mean([s[k] for s in stats])) for k in stats[0]})
            if not all(math.isfinite(x) for x in row.values()):
                raise ValueError("Nonfinite updates")
            unsafe=max(row["kl"],row["val_kl"])>.05 or any(
                row[k]<start_val[k]-.1 for k in ("coverage80","coverage96"))
            if unsafe:
                row["stop"]="KL or coverage"
            elif row["pinball"]<best:
                info["epoch"],best=epoch,row["pinball"]
                torch.save(model.state_dict(),folder/"best.pt")
            info["curves"].append(row)
            epoch_log(folder,row)
            if unsafe:
                break


def main():
    torch.set_num_threads(1)
    d,masks=panel()
    train,val=cached(d,masks)
    del d,masks
    for arm in ARMS[5:]:
        run(arm,train,val)


if __name__=="__main__":
    main()
