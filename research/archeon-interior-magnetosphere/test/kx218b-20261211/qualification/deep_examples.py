"""Prepare real first-orbit contexts and checksum-verified original-domain replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from cranmer_archive import FILES,read
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_fork"))
from deep_clock import SHORT_EDGES,context
from orbit_pilot import PAIRS


def hill_labels(r):
    if "known_entry" in r:
        observed={h:v for h,v in zip(r["edges"],r["known_entry"],strict=True)}
        return [observed.get(h) for h in (1,*SHORT_EDGES)]
    if not r["mask"]["first_hill"]:
        return [None]*(1+len(SHORT_EDGES))
    time=r["observed_periods"]
    horizon=r.get("horizon_periods",16)
    # An observed first event remains true at every later time. Unobserved time
    # beyond a study's cutoff is unknown even if another study followed longer.
    return [1 if r["pair"] and time<=h else 0 if h<=horizon else None for h in (1,*SHORT_EDGES)]


def prepare_local(paths,output):
    rows=[]; all_ids=set(); files={}; exclusions={}
    for path in paths:
        files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r["id"] in all_ids:
                raise ValueError("overlapping trajectories in local training data")
            all_ids.add(r["id"])
            y=hill_labels(r)
            if y[0]!=0:
                reason="in_context_or_initial" if y[0]==1 or r.get("inside") else "unresolved_context"
                exclusions[reason]=exclusions.get(reason,0)+1
                continue
            x,aux=context(r["mass"],r["cartesian"],r["birth_hill"],r["inner_period"])
            pair=PAIRS.tolist().index(list(r["pair"])) if r["pair"] else -1
            rows.append((r["id"],r["family"],r["split"],r.get("horizon",r.get("horizon_periods",16)),
                         x,aux,[-1 if v is None else v for v in y[1:]],pair))
    ids,groups,splits,horizons,x,aux,y,pair=zip(*rows)
    np.savez_compressed(output,ids=ids,families=groups,split=splits,horizon=horizons,x=np.stack(x),
                        aux=np.stack(aux),y=np.asarray(y,dtype=np.int8),pair=pair)
    return dict(files=files,considered=len(all_ids),eligible=len(rows),excluded=exclusions)


def prepare_published(path,name,output):
    data=read(path,name)
    x=data["X"]; y=data["y"]
    if x.shape[1:]!=(100,41) or y.shape!=(len(x),2) or list(data["labels"])[35:38]!=["m1","m2","m3"]:
        raise ValueError("unexpected author table")
    # Rows are systems, both shadow times stay attached. Keep the entire random distribution out of training.
    rng=np.random.default_rng(21802)
    order=rng.permutation(len(x))
    if name=="resonant":
        ids=order[:12288]
        split=np.repeat(["train","validation"],[10240,2048])
    else:
        ids=order[:4096]
        split=np.full(len(ids),"external")
    sample=np.array(x[ids],dtype=np.float32)
    targets=y[ids]
    if not np.isfinite(targets).all() or np.min(targets)<4-1e-4 or np.max(targets)>9.01:
        raise ValueError("author label outside documented follow-up")
    if not np.isfinite(sample).all() or np.any(sample[:,0,35:38]<=0):
        raise ValueError("invalid already-preprocessed time series")
    np.savez_compressed(output,x=sample,times=targets,ids=ids,split=split)
    return dict(doi="10.5281/zenodo.5501473",license="CC BY 4.0",distribution=name,
                author_file=FILES[name][0],published_md5=FILES[name][2],source_rows=len(x),
                sampled=len(ids),shadow_columns=2,first_context_periods=10000,
                last_sample_periods_range=[float(np.min(sample[:,-1,0])),float(np.max(sample[:,-1,0]))])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("local","random","resonant"))
    p.add_argument("output",type=Path)
    p.add_argument("inputs",nargs="+",type=Path)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    receipt=prepare_local(a.inputs,a.output) if a.mode=="local" else prepare_published(a.inputs[0],a.mode,a.output)
    receipt["sha256"]=hashlib.sha256(a.output.read_bytes()).hexdigest()
    a.output.with_suffix(".receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt))
