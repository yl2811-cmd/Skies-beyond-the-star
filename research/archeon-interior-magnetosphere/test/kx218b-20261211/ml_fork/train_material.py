"""Fit and independently score the contact module on complete, disjoint SPH suites."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from checkpoint_archive import archive
from sph_outcomes import CHANNELS,DOI,SCHEMA,TABLE_SHA,MaterialNet,read_table


def training_arrays(rows,device):
    x=np.asarray([r["x"] for r in rows],dtype=np.float32)
    f=np.asarray([r["fractions"] for r in rows],dtype=np.float32)
    p=np.array([[np.nan if v is None else v for v in r["aux"]] for r in rows],dtype=np.float32)
    # Signed orbital energy can span two orders of magnitude. This is an encoding
    # transform; evaluations below invert it and report error in physical units.
    p[:,2]=np.arcsinh(p[:,2])
    p[:,6]=np.log(np.maximum(p[:,6],1e-8))
    present=np.isfinite(p)
    return [torch.as_tensor(a,device=device) for a in (x,f,np.nan_to_num(p),present)]


def with_presence(f,exists):
    second=f[:,1]*exists
    return torch.stack((1.-f[:,2]-second,second,f[:,2]),dim=1)


def cost(model,arrays):
    x,y,props,mask=arrays
    f,exist,z=model(x)
    seen=(y[:,1]>1e-8).float()
    estimate=with_presence(f,seen)
    normalized=(props-model.aux_mean)/model.aux_scale
    prop_loss=F.smooth_l1_loss(z,normalized,reduction="none")
    return (5*(estimate-y).abs().mean()+
            .25*(torch.log1p(100*estimate[:,2])-torch.log1p(100*y[:,2])).abs().mean()+
            .2*F.binary_cross_entropy_with_logits(exist,seen)+
            .18*(prop_loss*mask).sum()/mask.sum().clamp_min(1))


def metrics(pred,true,exists=None):
    err=abs(pred-true)
    return dict(samples=len(true),mae_total_mass_fraction=err.mean(0).tolist(),
                median_absolute_error=np.median(err,axis=0).tolist(),p90_error=np.quantile(err,.9,axis=0).tolist(),
                mass_fraction_bias=(pred-true).mean(0).tolist(),signed_closure_max=float(max(abs(pred.sum(1)-1))),
                runner_presence_accuracy=float(np.mean(exists==(true[:,1]>1e-8))) if exists is not None else None)


def main(args):
    rows=read_table(args.table)
    train=np.array([i for i,r in enumerate(rows) if r["key"][0]=="lhs_1000" and r["key"][1]%5!=3])
    val=np.array([i for i,r in enumerate(rows) if r["key"][0]=="lhs_1000" and r["key"][1]%5==3])
    test=np.array([i for i,r in enumerate(rows) if r["key"][0]=="lhs_250"])
    start=time.monotonic()
    torch.manual_seed(21803);rng=np.random.default_rng(21803)
    model=MaterialNet().to(args.device)
    x,y,props,mask=arr=training_arrays(rows,args.device)
    model.mean.copy_(x[train].mean(0));model.scale.copy_(x[train].std(0))
    for i in range(len(CHANNELS)):
        v=props[train,i][mask[train,i]]
        model.aux_mean[i]=v.mean();model.aux_scale[i]=v.std().clamp_min(.05)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.003)
    best=None
    for epoch in range(args.epochs):
        order=rng.permutation(train)
        for ids in np.array_split(order,(len(order)+63)//64):
            loss=cost(model,[v[ids] for v in arr])
            if not torch.isfinite(loss): raise ValueError("non-finite material loss")
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()
        with torch.no_grad(): score=float(cost(model,[v[val] for v in arr]).cpu())
        if best is None or score<best["score"]:
            best=dict(score=score,epoch=epoch+1,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                      optimizer=copy.deepcopy(opt.state_dict()),numpy_state=copy.deepcopy(rng.bit_generator.state))
    model.load_state_dict(best["model"]);model.cpu().eval()
    x,y,props,mask=[v.cpu() for v in arr]
    normal=((x-model.mean)/model.scale).numpy()
    tree=cKDTree(normal[train])
    distances,neighbours=tree.query(normal[test],k=8)
    threshold=float(np.quantile(tree.query(normal[val],k=8)[0][:,-1],.95))
    with torch.no_grad():
        f,gate,aux=model(x)
        exists=gate.sigmoid()>=.5
        # Expected mass fractions marginalize stochastic runner survival. A sampled
        # realization uses the Bernoulli gate before conserving that realization's inventory.
        mean=with_presence(f,gate.sigmoid()).numpy()
        z=(aux*model.aux_scale+model.aux_mean).numpy()
    actual=props.numpy().copy()
    for values in (z,actual):
        values[:,2]=np.sinh(values[:,2]);values[:,6]=np.exp(values[:,6])
    aux_stats={}
    for j,name in enumerate(CHANNELS):
        ids=test[mask[test,j].numpy()]
        aux_stats[name]=dict(n=len(ids),mae=float(np.mean(abs(z[ids,j]-actual[ids,j]))),
                             p90=float(np.quantile(abs(z[ids,j]-actual[ids,j]),.9)))
    true=y.numpy()
    # Equal training catalogue for the local interpolation comparator.
    weights=1/np.maximum(distances,1e-6)**2
    knn=(true[train[neighbours]]*(weights/weights.sum(1,keepdims=True))[:,:,None]).sum(1)
    support=(distances[:,-1]<=threshold) & ((x[test].numpy()>=x[train].numpy().min(0))&
                                             (x[test].numpy()<=x[train].numpy().max(0))).all(1)
    report=dict(schema=SCHEMA,source_doi=DOI,source_sha256=TABLE_SHA,phase="first physical encounter",
                device=args.device,seconds=time.monotonic()-start,train=len(train),validation=len(val),external=len(test),
                heldout_suite="lhs_250",best_epoch=best["epoch"],mass_channel_order=["largest","second","debris"],
                all_test=metrics(mean[test],true[test],exists[test].numpy()),in_support=metrics(mean[test][support],true[test][support]),
                knn=metrics(knn,true[test]),perfect_merger=metrics(np.tile([1,0,0],(len(test),1)),true[test]),
                auxiliary_channels=aux_stats,physical_scope="nonrotating differentiated iron/silicate; no gas envelope",
                support_radius=threshold,fragment_size_labels=False)
    args.output.mkdir(parents=True,exist_ok=True)
    tmp=args.output/"material.pending";path=args.output/"material.pt"
    torch.save(dict(schema=SCHEMA,version="0.3.0",model=best["model"],optimizer=best["optimizer"],
                    numpy_state=best["numpy_state"],epoch=best["epoch"],source_sha256=TABLE_SHA,
                    support_examples=torch.tensor(normal[train]),support_radius=threshold),tmp)
    report["weights_sha256"]=archive(tmp).stem;tmp.replace(path)
    (args.output/"material-training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(args.output/"material-holdout.npz",case_id=[rows[i]["key"][1] for i in test],
                        truth=true[test],mean=mean[test],support=support,knn=knn,probability=gate[test].sigmoid().numpy())
    print(json.dumps(report["all_test"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("table",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--device",choices=("mps","cpu"),default="cpu");p.add_argument("--epochs",type=int,default=240)
    torch.set_num_threads(1)
    main(p.parse_args())
