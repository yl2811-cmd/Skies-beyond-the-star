"""Restore the whole-system clock through the common request entry and verify its independent holdout."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from kx218b import evaluate,weight
from system_forecast import to_request


def assemble(parent,root,version,components):
    previous=json.loads(parent.read_text())
    files={k:weight(parent,k) for k in previous["components"]}
    files.update(components)
    bundle=dict(version=version,parent=previous["version"],qualification="experimental",components={
        k:dict(file=os.path.relpath(v,root),sha256=hashlib.sha256(v.read_bytes()).hexdigest()) for k,v in files.items()})
    path=root/"bundle.json";path.write_text(json.dumps(bundle,indent=2)+"\n");return path


def verify(root,parent=None,version="0.5.0"):
    report=json.loads((root/"system-training.json").read_text());model=root/"system-clock.pt"
    assert hashlib.sha256(model.read_bytes()).hexdigest()==report["sha256"]
    assert (root/"weight-archive"/(report["sha256"]+".pt")).read_bytes()==model.read_bytes()
    if report["encoder_final_layer_l2_delta"]<=0:raise ValueError("parent SPOCK feature layer stayed fixed")
    bundle=assemble(parent or root.parent/"relative-flyby-v4/bundle.json",root,version,dict(system_clock=model))
    with np.load(root/"system-holdout.npz") as hold:
        p=hold["system_probability"];y=hold["labels"]
        if np.any(np.diff(p,axis=1)<-1e-7):raise ValueError("cumulative risk decreases")
        records={}
        for j in np.flatnonzero((hold["arm"]=="active")&(hold["layouts"]=="outer_giants")&(hold["members"]==16)):
            records[int(hold["seeds"][j])]=j
        for number,edge in enumerate((4,16,64,256,1024)):
            sel=(hold["horizon"]>=edge)&(y[:,number]>=0)
            assert abs(np.mean((p[sel,number]-y[sel,number])**2)-report["metrics"][f"all-{edge}"]["brier"])<1e-6
        successes=[]
        for path in sorted((root.parent/"system-field-reference").glob("multi-*.jsonl")):
            for line in path.read_text().splitlines():
                row=json.loads(line)
                if row["seed"] not in records or row["layout"]!="outer_giants" or row["nfield"]!=16:continue
                cfg=to_request(row);req=dict(action="whole_system_first_event",system=cfg)
                out=evaluate(bundle,req)
                if out["status"]!="whole_system_research_prediction":continue
                diff=float(np.max(abs(out["cumulative_first_event_probability"]-p[records[row["seed"]]])))
                if diff>3e-4:raise ValueError(f"dimensioned entry changed held-out probabilities by {diff}")
                successes.append(diff)
                if len(successes)==1:(root/"example-request.json").write_text(json.dumps(req,indent=2)+"\n")
                if len(successes)>=3:break
            if len(successes)>=3:break
    if len(successes)<3:raise ValueError("too few restored physical inputs")
    rec=dict(version=version,bundle_sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),
        sha256=report["sha256"],verified_finite_disk_examples=len(successes),maximum_probability_replay_error=max(successes),
        scope="first event after one inner orbit, finite disk members and Newtonian stars; no validated long orbital propagation",
        released_for_production=False)
    (root/"stage.json").write_text(json.dumps(rec,indent=2)+"\n");print(json.dumps(rec))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=ROOT/"results/system-clock-v5")
    p.add_argument("--parent",type=Path);p.add_argument("--version",default="0.5.0")
    a=p.parse_args();torch.set_num_threads(1);verify(a.root,a.parent,a.version)
