"""Calibrate projected two-body conjunctions against natural direct integrations; never read the actual Solar System."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from checkpoint_archive import archive
from conjunction_clock import SCHEMA,ConjunctionClock


def dataset(path,role,device):
    with np.load(path,allow_pickle=False) as f:
        if str(f["role"])!=role:raise ValueError("wrong training/validation/confirmation source role")
        return torch.tensor(f["x"],device=device),torch.tensor(f["y"],device=device),f["seeds"],str(f["source_sha256"])


def loss(model,x,y):
    pred=model(x).clamp(1e-7,1-1e-7);mask=y>=0
    return (F.binary_cross_entropy(pred,y.float().clamp_min(0),reduction="none")*mask).sum()/mask.sum()


def main(a):
    torch.set_num_threads(1);torch.manual_seed(21809);rng=np.random.default_rng(21809)
    xt,yt,its,st=dataset(a.folder/"train-features.npz","train",a.device)
    xv,yv,ivs,sv=dataset(a.folder/"validation-features.npz","validation",a.device)
    if set(its)&set(ivs):raise ValueError("family leakage")
    net=ConjunctionClock().to(a.device)
    net.mean.copy_(xt.flatten(0,1).mean(0));net.scale.copy_(xt.flatten(0,1).std(0).clamp_min(.01))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.012)
    best=None
    for epoch in range(160):
        for batch in np.array_split(rng.permutation(len(xt)),max(1,len(xt)//128)):
            value=loss(net,xt[batch],yt[batch]);opt.zero_grad();value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        with torch.no_grad():val=float(loss(net,xv,yv).cpu())
        if best is None or val<best["val"]:
            best=dict(epoch=epoch+1,val=val,model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                      optimizer=copy.deepcopy(opt.state_dict()),numpy_state=copy.deepcopy(rng.bit_generator.state))
        if epoch+1-best["epoch"]>20:break
    net.cpu().load_state_dict(best["model"]);net.eval()
    xc,yc,ics,sc=dataset(a.folder/"candidate_confirmation-features.npz","candidate_confirmation","cpu")
    if set(ics)&(set(its)|set(ivs)):raise ValueError("confirmation overlaps training")
    with torch.no_grad():raw=net(xc).numpy()
    y=yc.numpy();score={}
    for j,edge in enumerate((4,16)):
        ok=y[:,j]>=0
        labels=y[ok,j];p=raw[ok,j];bl=float(yt[yt[:,j]>=0,j].float().mean().cpu())
        score[str(edge)]=dict(n=len(p),events=int(labels.sum()),prediction=float(p.mean()),
                             brier=float(np.mean((p-labels)**2)),training_constant_brier=float(np.mean((bl-labels)**2)))
    path=a.folder/"conjunction.pt";tmp=path.with_suffix(".pending")
    torch.save(dict(schema=SCHEMA,source_sha256=dict(train=st,validation=sv),parent_bundle_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest(),
                    **best),tmp)
    digest=archive(tmp).stem;tmp.replace(path)
    report=dict(schema=SCHEMA,sha256=digest,device=a.device,epoch=best["epoch"],training_families=len(set(its)),
                validation_families=len(set(ivs)),confirmation_families=len(set(ics)),raw_early_head=score,
                data_sha256=dict(train=st,validation=sv,candidate_confirmation=sc),
                inference="refinement limited to 4 rock + 4 giant/no disk; early risk capped at inherited 64P risk in the public path")
    (a.folder/"conjunction-training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("parent",type=Path)
    p.add_argument("--device",choices=("mps","cpu"),default="cpu");main(p.parse_args())
