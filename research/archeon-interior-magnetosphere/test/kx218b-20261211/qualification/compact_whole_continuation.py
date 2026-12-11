"""Extend the frozen compact 34-body numerical reference without re-integrating already measured events."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from compact_whole_reference import SPEC
from system_reference import track


def one(job):
    row,epochs=job;old=row["records"].get("active",{}).get("known_any")
    if not old or old[0]!=0:return dict(seed=row["seed"],status="no_valid_context",late=[None,None])
    if old[-1]==1:return dict(seed=row["seed"],status="measured_earlier_event",late=[1,1])
    traces=[track(row,kind,True,epochs[-1]) for kind in ("ias15","bs")];y=[]
    for e in epochs:
        vals=[]
        for d in traces:
            if d["conservation_max"]>2e-8:vals.append(None)
            elif d["cause"] is None:vals.append(0 if d["t"]+1e-8>=e else None)
            elif d["t"]+2*d["dt"]<e:vals.append(1)
            elif d["t"]-2*d["dt"]>e:vals.append(0)
            else:vals.append(None)
        y.append(vals[0] if vals[0]==vals[1] else None)
    return dict(seed=row["seed"],status="direct_repeated_long",late=y,tracks=traces)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("input",type=Path);p.add_argument("role",choices=("train","validation","test"));p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    spec=json.loads(SPEC.read_text());rule=json.loads((SPEC.parent/"compact-whole-long.json").read_text());n=rule["selected_first_per_role"][a.role];start=spec[a.role]["first_seed"]
    rows=[]
    with a.input.open() as f:
        for line in f:
            r=json.loads(line)
            if r["seed"]>=start+n:break
            if r["role"]!=a.role or r["seed"]!=start+len(rows):raise ValueError("wrong reference seed sequence")
            rows.append(r)
    if len(rows)!=n:raise ValueError("early cohort not yet complete for the prespecified continuation")
    if a.output.exists():raise FileExistsError(a.output)
    pending=a.output.with_suffix(".partial");done=set()
    if pending.exists():done={json.loads(l)["seed"] for l in pending.read_text().splitlines()}
    with pending.open("a") as f,ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(one,[(z,rule["extended_inner_periods"]) for z in rows if z["seed"] not in done],chunksize=1):
            f.write(json.dumps(r,allow_nan=False)+"\n");f.flush()
    pending.replace(a.output)
