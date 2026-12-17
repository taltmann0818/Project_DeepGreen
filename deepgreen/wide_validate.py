"""Verify restored checkpoints on the validation partition, independent of epoch logs."""
import json
from pathlib import Path
import numpy as np
import torch

from .wide_data import ARMS, OUT, BASE, digest, log
from .wide_control import checked,entries
from .wide_eval import checkpoints
from .wide_export import Export
from .tft_train import validate


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    hidden,labels=[],[]
    for item in entries():
        if "shard" not in item or not item["sha256"]:
            continue
        path=OUT/"cache"/f'{item["shard"]:03d}.npz'
        checked(path,item["sha256"])
        with np.load(path) as a:
            ok=(a["day"]>=1770)&(a["day"]<=1880)&np.isfinite(a["residual"])
            hidden.append(a["h"][ok])
            labels.append(a["y"][ok])
    x=torch.from_numpy(np.concatenate(hidden))
    y=torch.tensor(np.concatenate(labels),dtype=torch.float32)
    assert len(y)==416518
    errors={}
    for arm in ARMS[3:]:
        info=checkpoints(arm)
        saved=Export(arm).eval()
        q=torch.cat([saved.decode(h) for h in x.split(4096)])
        row=info["curves"][info["epoch"]-1] if info["epoch"] else info["start_val"]
        values=validate(q,y)
        errors[arm]={k:abs(v-row[k]) for k,v in values.items()}
        assert errors[arm]["pinball"]<1e-7 and max(errors[arm].values())<1e-5
        print(arm,info["epoch"],values["pinball"],flush=True)
    path=OUT/"validation-audit.json"
    path.write_text(json.dumps(errors,indent=2))
    log(phase="selection_verified",rows=len(y),worker=digest(Path(__file__)),sha256=digest(path))


if __name__=="__main__":
    main()
