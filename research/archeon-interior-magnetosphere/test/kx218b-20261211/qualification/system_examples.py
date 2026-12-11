"""Cache first-orbit observations and separately censored full-system labels; no later state enters the inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from system_clock import EDGES,from_parent
from system_inputs import system_inputs


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(path,target,parent,whole_parent=False):
    if whole_parent:
        from system_forecast import load_system_model
        model,_=load_system_model(parent)
    else:model=from_parent(parent).eval()
    series=[];local=[];pairs=[];systems=[];meta=[];trio_offset=[0];pair_offset=[0]
    skipped={}
    for line in path.read_text().splitlines():
        row=json.loads(line)
        if row.get("exam_role") in ("test","confirm","observed_solar_exam") or row.get("source")=="DE440s":
            raise ValueError("sealed examination data cannot enter the training-feature cache")
        if row["birth_event"]:
            skipped["birth_event"]=skipped.get("birth_event",0)+1
        for arm,record in row["records"].items():
            if record["known_any"][0]!=0:
                skipped["before_context_or_unknown"]=skipped.get("before_context_or_unknown",0)+1
                continue
            try:
                x,l,p,s=system_inputs(row,arm=="active")
            except ValueError:
                skipped["unbound"]=skipped.get("unbound",0)+1
                continue
            with torch.no_grad():z=model.prepare_series(torch.tensor(x)).numpy()
            if not all(np.isfinite(v).all() for v in (z,l,p,s)):
                raise ValueError("non-finite system training input")
            known=dict(zip(row["edges"],record["known_any"]))
            causes=dict(zip(row["edges"],record["known_cause"]))
            y=[known.get(e) if known.get(e) is not None else -1 for e in EDGES]
            name_pair=-1
            if "named_hill" in causes.values() and record["consensus_pair"]:
                i,j=record["consensus_pair"];a,b=np.triu_indices(row["named"],1)
                name_pair=int(np.flatnonzero((a==i-1)&(b==j-1))[0])
            meta.append(dict(seed=row["seed"],layout=row["layout"],members=row["nfield"],nrock=row["nrock"],
                        named=row["named"],arm=arm,labels=y,cause=[causes.get(e) for e in EDGES],
                        horizon=max(row["edges"]),pair=name_pair,role=row.get("exam_role"),
                        outer_giant_ratio=row.get("mars_jupiter_axis_ratio")))
            series.append(z);local.append(l);pairs.append(p);systems.append(s)
            trio_offset.append(trio_offset[-1]+len(l));pair_offset.append(pair_offset[-1]+len(p))
    receipt=dict(source=path.name,sha256=sha(path),parent_sha256=sha(parent),skipped=skipped,
                 schema="whole-system causal features 1P + interval event masks v1")
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.savez_compressed(f,series=np.concatenate(series),local=np.concatenate(local),pairs=np.concatenate(pairs),
            system=np.stack(systems),trios=trio_offset,pair_offsets=pair_offset,
            meta=json.dumps(meta),receipt=json.dumps(receipt))
    tmp.replace(target)
    print(path.name,len(meta),skipped,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("input",type=Path)
    p.add_argument("output",type=Path);p.add_argument("parent",type=Path);p.add_argument("--whole-parent",action="store_true");a=p.parse_args()
    torch.set_num_threads(1)
    prepare(a.input,a.output,a.parent,a.whole_parent)
