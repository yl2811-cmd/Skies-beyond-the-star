"""Fit censored encounter geometry on natural passages and compare with the osculating conic."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from checkpoint_archive import archive
from flyby_model import FlybyNet,SCHEMA,geometry_inputs,likelihood,probabilities


@torch.no_grad()
def score(model,x,y,hit,ids):
    x=x[ids];y=y[ids];hit=hit[ids];exterior=~hit
    p=probabilities(model,x,x[:,1])
    conic=x[:,0]<=x[:,1]
    cdf=probabilities(model,x,y)
    pit=((cdf[exterior]-p[exterior])/(1-p[exterior]).clamp_min(1e-8)).clamp(0,1)
    return dict(n=len(ids),physical_contacts=int(hit.sum()),mean_contact_probability=float(p.mean()),
                brier=float(((p-hit.float())**2).mean()),conic_brier=float((conic!=hit).float().mean()),
                conic_wrong_contact=int((conic&~hit).sum()),conic_missed_contact=int((~conic&hit).sum()),
                censored_nll=float(likelihood(model,x,y,hit)),
                exterior_conditional_80pct_coverage=float(((.1<=pit)&(pit<=.9)).float().mean()) if len(pit) else None)


def main(a):
    start=time.monotonic();data=[];digests={}
    for path in a.inputs:
        digests[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        data+=list(map(json.loads,path.read_text().splitlines()))
    if len(set(r["id"] for r in data))!=len(data):raise ValueError("same parent trajectory supplied twice")
    rows=[r for r in data if r["status"]=="qualified"]
    ids=np.array([r["id"] for r in rows])
    x=np.array([geometry_inputs(r["relative_position"],r["relative_velocity"],r["mu"],r["hill"],r["surface"],
                                r["pair_mass_ratio"],r["giant_rock"]) for r in rows])
    y=np.array([np.log(r["event_distance"]/r["hill"]) for r in rows],dtype=np.float32)
    hit=np.array([r["event"]=="surface_contact" for r in rows])
    train=np.flatnonzero(~np.isin(ids%10,[0,7,3]))
    val=np.flatnonzero(ids%10==3);test=np.flatnonzero(np.isin(ids%10,[0,7]))
    torch.manual_seed(21804);rng=np.random.default_rng(21804)
    x,y,hit=[torch.as_tensor(v,device=a.device) for v in (x,y,hit)]
    model=FlybyNet().to(a.device)
    model.mean.copy_(x[train].mean(0));model.scale.copy_(x[train].std(0).clamp_min(.05))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.004)
    best=None
    for epoch in range(a.epochs):
        for group in np.array_split(rng.permutation(train),(len(train)+63)//64):
            loss=likelihood(model,x[group],y[group],hit[group])
            if not torch.isfinite(loss):raise ValueError("unstable tail likelihood")
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()
        with torch.no_grad():value=float(likelihood(model,x[val],y[val],hit[val]).cpu())
        if best is None or value<best["val_nll"]:
            best=dict(val_nll=value,epoch=epoch+1,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                      optimizer=copy.deepcopy(opt.state_dict()),numpy_state=copy.deepcopy(rng.bit_generator.state))
    model.cpu().load_state_dict(best["model"]);model.eval()
    x,y,hit=[v.cpu() for v in (x,y,hit)]
    giant=np.asarray([r["giant_rock"] for r in rows],bool)
    metrics={k:score(model,x,y,hit,v) for k,v in (("all",test),("giant_rock",test[giant[test]]),
              ("other",test[~giant[test]]))}
    a.output.mkdir(parents=True,exist_ok=True)
    path=a.output/"flyby.pt";tmp=path.with_suffix(".pending")
    torch.save(dict(schema=SCHEMA,model=best["model"],optimizer=best["optimizer"],epoch=best["epoch"],
                    source_sha256=digests,numpy_state=best["numpy_state"],minimum=x[train].amin(0),maximum=x[train].amax(0)),tmp)
    weights=archive(tmp).stem;tmp.replace(path)
    report=dict(schema=SCHEMA,weights_sha256=weights,device=a.device,inputs=digests,seen=len(data),
                accepted=len(rows),train=len(train),validation=len(val),test=len(test),best_epoch=best["epoch"],
                metrics=metrics,seconds=time.monotonic()-start,
                meaning="conditional on an incoming pair crossing its opening Hill boundary; physical contacts are left-censored")
    (a.output/"flyby-training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(a.output/"flyby-holdout.npz",ids=ids[test],x=x[test].numpy(),log_observed=y[test].numpy(),
                        contact=hit[test].numpy(),giant_rock=giant[test])
    print(json.dumps(metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("inputs",nargs="+",type=Path);p.add_argument("--device",choices=("cpu","mps"),default="cpu")
    p.add_argument("--epochs",type=int,default=160);torch.set_num_threads(1);main(p.parse_args())
