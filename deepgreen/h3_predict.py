"""Score all five frozen graphs, verify Rust parity and truncated inputs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import onnxruntime as ort

from .h3_data import ARMS, BINARY, GRAPHS, MODEL, OUT, RUNTIME, RUNNER, checked, digest, events, log, read, sessions
from .tft_verify import rust_date


def session(arm):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=1
    return ort.InferenceSession(str(GRAPHS[arm]),opt,providers=["CPUExecutionProvider"])


def rust(net,x,s):
    pieces=[]
    for first in range(0,len(x),256):
        a=x[first:first+256]
        scale=s[first:first+256]
        assert a.dtype==scale.dtype==np.float32
        net.stdin.write(len(a).to_bytes(4,"little")+a[:,:30].tobytes()+a[:,30:].tobytes()+scale.tobytes())
        net.stdin.flush()
        pieces.append(np.frombuffer(net.stdout.read(len(a)*84),dtype="<f4").reshape(len(a),3,7))
    return np.log(np.concatenate(pieces).astype(float))-s[:,0,None,None]


def infer(net,x):
    return np.concatenate([net.run(None,{"x":x[j:j+512]})[0] for j in range(0,len(x),512)])


def batch(task):
    arms,ts,folders,hashes=task
    at=sessions().close_at.to_numpy()+60
    nets={a:session(a) for a in arms if a!="V3"}
    proc=None
    if "V3" in arms:
        proc=subprocess.Popen([RUNNER,RUNTIME,MODEL],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={})
    meta={a:{} for a in arms}
    try:
        for t in ts:
            path=OUT/"cache"/f"{t}.npz"
            checked(path,hashes[str(t)])
            with np.load(path) as f:
                x,s=f["x"],f["scale"]
                ticker=f["ticker"]
            for a in arms:
                target=folders[a]/f"{t}.npy"
                q=None
                if target.exists():
                    try:
                        cached=np.load(target)
                        if cached.shape==(len(x),3,7) and np.isfinite(cached).all():
                            q=cached
                    except Exception:
                        q=None
                if q is None:
                    q=rust(proc,x,s) if a=="V3" else infer(nets[a],x)
                    assert q.shape==(len(x),3,7) and np.isfinite(q).all()
                    np.save(target,q)
                prefix=OUT/f"prefix-{t}.npz"
                if prefix.exists():
                    with np.load(prefix) as f:
                        px,ps=f["x"],f["scale"]
                    if a=="V3":
                        d=dict(at=at[:t+1],day=np.full(len(px),t),ticker=ticker[:len(px)],x=px,scale=ps)
                        test=np.log(rust_date(d,np.arange(len(px)),BINARY))-ps[:,0,None,None]
                    else:
                        test=infer(nets[a],px)
                    err=np.max(abs(q[:len(px)]-test))
                    print(a,"prefix",t,err,flush=True)
                    np.testing.assert_allclose(q[:len(px)],test,rtol=0,atol=1e-6)
                meta[a][str(t)]=digest(target)
            if (t-2514)%12==0:
                print(arms,t,len(x),time.strftime("%H:%M:%S"),flush=True)
    finally:
        if proc:
            proc.stdin.write(bytes(4))
            proc.stdin.close()
            assert proc.wait()==0
    return meta


def main():
    src=OUT/"inputs.json"
    checked(src,next(e["inputs"] for e in events() if e["phase"]=="features"))
    info=read(src)
    for name,h in info["files"].items():
        checked(Path(name),h)
    ts=list(range(info["first"],info["last"]+1))
    starts=[e for e in events() if e.get("status")=="started"]
    ended={e["run_id"] for e in events() if e.get("status") in ("finished","failed") or e.get("phase")=="inference"}
    pending={e["arm"]:e for e in starts if e["run_id"] not in ended}
    arms=[a for a in ARMS if not (OUT/a/"predictions.json").exists()]
    folders={}
    records={}
    new_arms=[a for a in arms if a not in pending]
    if len(starts)+len(new_arms)>7:
        raise ValueError("Trial limit")
    next_idx=len(starts)
    for a in arms:
        folders[a]=OUT/a
        folders[a].mkdir(exist_ok=True)
        if a in pending:
            prev=pending[a]
            rec=dict(arm=a,seed=prev["seed"],run_id=prev["run_id"],trial_count=prev["trial_count"],
                     remaining=prev["remaining"],inputs=digest(src),checkpoint=digest(GRAPHS[a]),
                     worker=digest(Path(__file__)))
        else:
            next_idx+=1
            rec=dict(arm=a,seed=int(a[1:]) if a.startswith("E") else (17 if a=="T217" else "unknown"),
                     run_id=digest(src)[:7]+"-"+a+"-"+str(next_idx),trial_count=next_idx,remaining=7-next_idx,
                     inputs=digest(src),checkpoint=digest(GRAPHS[a]),worker=digest(Path(__file__)))
            log(phase="trial",status="started",**rec)
        records[a]=rec
    jobs=[]
    other=tuple(a for a in arms if a!="V3")
    if other:
        jobs.append((other,ts))
    if "V3" in arms:
        v3_cached=[t for t in ts if (folders["V3"]/f"{t}.npy").exists()]
        v3_missing=[t for t in ts if not (folders["V3"]/f"{t}.npy").exists()]
        parts=[v3_missing[i::4] for i in range(4)]
        parts[0]=v3_cached+parts[0]
        jobs.extend([(("V3",),part) for part in parts if part])
    results={a:{} for a in arms}
    failures={}
    with ThreadPoolExecutor(4) as pool:
        futures=[(group,pool.submit(batch,(group,part,folders,info["cache"]))) for group,part in jobs]
        for group,future in futures:
            try:
                for a,d in future.result().items():
                    results[a].update(d)
            except Exception as exc:
                for a in group:
                    failures[a]=exc
    for a in arms:
        if a in failures:
            log(phase="trial",status="failed",failure=repr(failures[a]),**records[a])
        else:
            assert set(results[a])==set(info["cache"])
            dst=folders[a]/"predictions.json"
            dst.write_text(json.dumps(results[a],sort_keys=True))
            log(phase="inference",status="verified",predictions=digest(dst),**records[a])
    if failures:
        raise next(iter(failures.values()))


if __name__=="__main__":
    main()
