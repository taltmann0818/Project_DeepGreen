"""Isolated post-close SIP refresh for the final outcome date only."""
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pandas as pd

from .build import normalize,calendar,digest
from .download import Client,collect
from .splits import load

ROOT=Path("data/sip-20261215")
OUT=Path("reports/tempus-h3-2026")


def run():
    query=dict(start="2026-12-15",end="2026-12-16",feed="sip",timeframe="1Day",adjustment="split",asof="-")
    days=calendar(query)
    query["end"]="2026-12-16T16:05:00-05:00"
    assert len(days)==2 and datetime.now(timezone.utc).timestamp()>int(days.close_at.iloc[-1])+3600
    panel,_=load(ROOT,reconstructed=True)
    before=pq.read_table(ROOT/"snapshot/ohlcv.parquet",filters=[("session_index","=",2753)],
                         columns=["symbol","close"]).to_pandas().set_index("symbol")
    names=sorted(set(before.index)&set(panel.maps)|{"SPY"})
    folder=OUT/"tail"
    folder.mkdir(exist_ok=True)
    client=Client()
    pieces=[]
    hashes={}
    for i in range(0,len(names),64):
        path=folder/f"{i:05d}.parquet"
        collect(client,query,names[i:i+64],path)
        table=pq.read_table(path)
        hashes[path.name]=digest(path)
        good,bad=normalize(table,days,table.schema.metadata[b"received"].decode())
        if len(bad):
            bad.to_csv(folder/f"{i:05d}.invalid.csv")
        pieces.append(good)
    df=pd.concat(pieces)
    overlap=df[df.session_index==0].set_index("symbol")
    end=df[df.session_index==1].set_index("symbol")
    ok=overlap.index[np.isclose(before.loc[overlap.index,"close"],overlap.close,rtol=1e-6,atol=1e-6)]
    keep=end.index.intersection(ok)
    print("requested",len(names),"overlap",len(ok),"current",len(end),"usable",len(keep),flush=True)
    assert "SPY" in keep and len(keep)>.95*len(names)
    result=end.loc[keep].reset_index()
    result["session_index"]=2754
    dst=OUT/"dec16.parquet"
    result.to_parquet(dst,index=False)
    (OUT/"tail.json").write_text(json.dumps(dict(query=query,hashes=hashes,requested=len(names),
        overlap=len(ok),bars=len(end),usable=len(keep),sha256=digest(dst)),indent=2))


if __name__=="__main__":
    run()
