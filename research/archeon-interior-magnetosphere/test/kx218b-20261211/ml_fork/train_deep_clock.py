"""Train on Newtonian first-entry labels with original-domain replay and an external test."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from checkpoint_archive import archive
from deep_clock import DeepClock,LATE_EDGES,SCHEMA,SHORT_EDGES,bounds,interval_nll


def load_examples(path,device,published):
    receipt=json.loads(path.with_suffix(".receipt.json").read_text())
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=receipt["sha256"]:
            raise ValueError("example receipt does not match input")
    with np.load(path,allow_pickle=False) as blob:
        d={k:blob[k] for k in blob.files}
    if published:
        logtime=d["times"]
        if logtime.shape!=(len(d["ids"]),2): raise ValueError("expected paired shadow times")
        edge=np.log10(LATE_EDGES)[None,None,:]
        hit=(logtime[:,:,None]<=edge)&(logtime[:,:,None]<9)
        d["known"]=hit.astype(np.int8)
        d["limits"]=np.asarray([[bounds(y) for y in a] for a in hit])
    else:
        d["limits"]=np.asarray([bounds(y) for y in d["y"]])
    d["receipt"]=receipt
    for k in ("x","aux","limits","pair"):
        if k in d:
            d[k]=torch.as_tensor(d[k],device=device)
    return d


def local_loss(model,d,ids):
    logs,pairs=model.local(d["x"][ids],d["aux"][ids])
    score=interval_nll(logs,d["limits"][ids]).mean()
    target=d["pair"][ids]
    observed=target>=0
    # Normalized by all trajectories: cases with unknown encounter pair contribute no pair supervision.
    if observed.any():
        score=score+F.cross_entropy(pairs[observed],target[observed],reduction="sum")/len(ids)
    return score


def source_loss(model,d,ids):
    logs=model.published(d["x"][ids])
    limits=d["limits"][ids]
    return .5*(interval_nll(logs,limits[:,0]).mean()+interval_nll(logs,limits[:,1]).mean())


def select(d,split):
    return np.flatnonzero(d["split"]==split)


@torch.no_grad()
def mean_loss(fn,model,d,ids):
    return sum(float(fn(model,d,g).cpu())*len(g) for g in np.array_split(ids,max(1,(len(ids)+127)//128)))/len(ids)


def fit(mode,local,source,device,epochs):
    torch.manual_seed(21802)
    rng=np.random.default_rng(21802)
    model=DeepClock(pretrained=mode!="scratch").to(device)
    a,b=select(local,"train"),select(source,"train")
    va,vb=select(local,"validation"),select(source,"validation")
    model.aux_mean.copy_(local["aux"][a].mean(0))
    model.aux_scale.copy_(local["aux"][a].std(0).clamp_min(.05))
    theta={k:p.detach().cpu().clone() for k,p in model.encoder.named_parameters()}
    shared=[*model.encoder.parameters(),*model.regressor.parameters()]
    opt=torch.optim.AdamW([dict(params=shared,lr=.00015 if mode!="scratch" else .001),
                            dict(params=[*model.early.parameters(),*model.pairs.parameters()],lr=.0015)])
    for layer in (model.encoder,model.regressor):
        layer.requires_grad_(mode=="scratch")
    best=None
    for epoch in range(epochs):
        if epoch==4 and mode=="transfer":
            model.encoder.requires_grad_(True)
            model.regressor.requires_grad_(True)
        order=rng.permutation(a)
        source_order=rng.permutation(b)
        # Each epoch covers every local and every replay system exactly once.
        steps=max((len(order)+95)//96,(len(source_order)+255)//256)
        for ids,jds in zip(np.array_split(order,steps),np.array_split(source_order,steps),strict=True):
            loss=local_loss(model,local,ids)+source_loss(model,source,jds)
            if not torch.isfinite(loss): raise FloatingPointError("non-finite joint likelihood")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
        val_local=mean_loss(local_loss,model,local,va)
        val_source=mean_loss(source_loss,model,source,vb)
        value=val_local+val_source
        if best is None or value<best["objective"]:
            best=dict(epoch=epoch+1,objective=value,validation_local=val_local,validation_replay=val_source,
                      model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                      optimizer=copy.deepcopy(opt.state_dict()),numpy_state=copy.deepcopy(rng.bit_generator.state))
    model.load_state_dict(best["model"])
    best["shared_encoder_delta_l2"]=float(sum((p.detach().cpu()-theta[k]).square().sum()
                                               for k,p in model.encoder.named_parameters()).sqrt())
    return model.eval(),best


def scores(pred,y):
    mask=(y>=0)
    if not mask.any(): return dict(known=0,unknown=len(y))
    error=(pred[mask]-y[mask])**2
    return dict(known=int(mask.sum()),unknown=int((~mask).sum()),brier=float(error.mean()),
                predicted=float(pred[mask].mean()),observed=float(y[mask].mean()),
                whole_sample_brier_bounds=[float((error.sum()+v)/len(y)) for v in
                    (np.minimum(pred[~mask]**2,(1-pred[~mask])**2).sum(),
                     np.maximum(pred[~mask]**2,(1-pred[~mask])**2).sum())])


@torch.no_grad()
def evaluate(model,local,external):
    result={}; raw={}
    ids=select(local,"test")
    logs,pairs=model.local(local["x"][ids],local["aux"][ids])
    pred=(-torch.expm1(logs)).cpu().numpy()
    pairs=pairs.softmax(dim=1).cpu().numpy()
    for f in ["all",*sorted(set(local["families"][ids]))]:
        group=np.ones(len(ids),bool) if f=="all" else local["families"][ids]==f
        res={}
        for j,h in enumerate(SHORT_EDGES):
            eligible=group&(local["horizon"][ids]>=h)
            res[str(h)]=scores(pred[eligible,j],local["y"][ids[eligible],j])
        result[f]=res
    raw.update(ids=local["ids"][ids],short=pred,pair=pairs)
    long=[]
    for group in np.array_split(np.arange(len(external["ids"])),32):
        long.append((-torch.expm1(model.published(external["x"][group]))).cpu().numpy())
    long=np.concatenate(long)
    result["published_external"]={str(int(h)):scores(np.repeat(long[:,j],2),external["known"][:,:,j].ravel())
                                  for j,h in enumerate(LATE_EDGES)}
    raw.update(external_ids=external["ids"],late=long)
    return result,raw


def main(args):
    local,source,external=[load_examples(p,args.device,pub) for p,pub in
                           ((args.local,False),(args.replay,True),(args.external,True))]
    if source["receipt"]["distribution"]!="resonant" or external["receipt"]["distribution"]!="random":
        raise ValueError("invalid training or external distribution")
    start=time.monotonic()
    report=dict(schema=SCHEMA,device=args.device,epochs=args.epochs,torch=str(torch.__version__),
                sample_sha256=[d["receipt"]["sha256"] for d in (local,source,external)],
                local_splits={s:len(select(local,s)) for s in ("train","validation","test")},
                replay_splits={s:len(select(source,s)) for s in ("train","validation")},external=len(external["ids"]),
                metrics={})
    args.output.mkdir(parents=True,exist_ok=True)
    for mode in ("frozen","scratch","transfer"):
        model,best=fit(mode,local,source,args.device,args.epochs)
        values,raw=evaluate(model,local,external)
        np.savez_compressed(args.output/(mode+"-predictions.npz"),**raw)
        report["metrics"][mode]={k:best[k] for k in ("epoch","validation_local","validation_replay","shared_encoder_delta_l2")}
        report["metrics"][mode]["scores"]=values
        if mode=="transfer":
            path=args.output/"deep-clock.pt"
            tmp=path.with_suffix(".pending")
            torch.save(dict(schema=SCHEMA,version="0.2.0",model=best["model"],optimizer=best["optimizer"],
                            numpy_state=best["numpy_state"],epoch=best["epoch"],sample_sha256=report["sample_sha256"]),tmp)
            archived=archive(tmp)
            tmp.replace(path)
            report["weights_sha256"]=archived.stem
            ids=select(local,"test")[:64]
            x=local["x"][ids];aux=local["aux"][ids]
            with torch.no_grad():
                before=model.local(x,aux)[0].cpu()
                report["cpu_device_max_local_logsurvival_difference"]=float((before-model.cpu().local(x.cpu(),aux.cpu())[0]).abs().max())
        print(mode,best["epoch"],values["all"]["1024"],flush=True)
    report["seconds"]=time.monotonic()-start
    (args.output/"deep-training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("local","replay","external","output"):p.add_argument(name,type=Path)
    p.add_argument("--device",choices=("cpu","mps"),default="cpu")
    p.add_argument("--epochs",type=int,default=32)
    torch.set_num_threads(1)
    main(p.parse_args())
