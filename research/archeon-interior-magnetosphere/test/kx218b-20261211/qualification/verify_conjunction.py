"""Score the new early head after the inherited 64P ceiling through the real bundle, with disjoint confirmation families."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from benchmark_gate import cohort_ci,verified_exam
from kx218b import whole_clock
from system_forecast import to_request
from verify_system_clock import assemble


def main(root):
    rules,_=verified_exam();spec=rules["tests"]["siblings"]
    train=json.loads((root/"conjunction-training.json").read_text())
    weights=root/"conjunction.pt"
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=train["sha256"]:raise ValueError("weight mismatch")
    parent=root.parent/"secular-orbits-v8/bundle.json";bundle=assemble(parent,root,"0.9.0",dict(conjunction=weights))
    current,prior=whole_clock(bundle),whole_clock(parent)
    preds=[];base=[];groups=[];truth=[];paths=[];source=root/"candidate_confirmation.jsonl"
    recipe=json.loads((ROOT/"qualification/benchmark_v1/early-clock-training.json").read_text())
    ids=set();rule=recipe["candidate_confirmation"]
    allowed=set(range(rule["start"],rule["start"]+rule["count"]))
    example=False
    for line in source.read_text().splitlines():
        row=json.loads(line)
        if row["exam_role"]!="candidate_confirmation" or row["seed"] not in allowed:raise ValueError("wrong independent exam")
        key=(row["seed"],row["layout"]);ids.add(key)
        rec=row["records"].get("active")
        if not rec or rec["known_any"][0]!=0:continue
        y=[rec["known_any"][row["edges"].index(k)] for k in (4,16)]
        cfg=to_request(row);p=current(cfg);b=prior(cfg)
        paths.append(p["status"])
        if "cumulative_first_event_probability" not in p:continue
        a=np.array(p["cumulative_first_event_probability"]);z=np.array(b["cumulative_first_event_probability"])
        if not np.array_equal(a[2:],z[2:]) or np.any(np.diff(a)<0):raise ValueError("later risk drift or nonmonotone probability")
        groups.append(row["seed"]);preds.append(a[:2]);base.append(z[:2]);truth.append(y)
        if not example and y[-1]==1:
            (root/"example-request.json").write_text(json.dumps(dict(action="whole_system_first_event",system=cfg),indent=2)+"\n")
            example=True
    assert len(ids)==len(allowed)*len(recipe["variants"])
    arr=np.asarray(preds);prev=np.asarray(base);y=np.asarray(truth,dtype=float);seed=np.asarray(groups)
    fit=np.load(root/"train-features.npz")["y"]
    scored={}
    for j,edge in enumerate((4,16)):
        ok=np.isfinite(y[:,j]);target=y[ok,j];p=arr[ok,j];b=prev[ok,j]
        err=(p-target)**2;prior_err=(b-target)**2;const=np.mean(fit[fit[:,j]>=0,j])
        args=(seed[ok],(1-rules["confidence"])/(2*3*3),rules["bootstrap_resamples"],np.random.default_rng(21809+edge))
        ci=cohort_ci(err-prior_err,*args);gain=cohort_ci(err-(const-target)**2,*args)
        bias=cohort_ci(p-target,*args);brier_ci=cohort_ci(err,*args)
        scored[str(edge)]=dict(scored=int(ok.sum()),positive_families=len(set(seed[ok][target==1])),
            negative_families=len(set(seed[ok][target==0])),observed=float(target.mean()),prediction=float(p.mean()),
            brier=float(err.mean()),previous_brier=float(prior_err.mean()),vs_previous_ci=ci,vs_constant_ci=gain,
            bias_ci=bias,brier_ci=brier_ci,below_predeclared_gain=gain[1]<=spec["maximum_loss_against_constant_baseline"])
    rep=dict(version="0.9.0",weights_sha256=train["sha256"],candidate_confirm_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        independent_families=len(allowed),post_context=len(paths),served=len(y),scores=scored,longer_probabilities_unchanged=True,
        production=False)
    (root/"stage.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n");print(json.dumps(rep))


if __name__=="__main__":
    torch.set_num_threads(1);main(ROOT/"results/early-clock-v9")
