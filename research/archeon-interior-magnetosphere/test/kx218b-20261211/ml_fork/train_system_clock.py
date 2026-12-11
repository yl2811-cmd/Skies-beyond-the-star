"""Fine-tune the final SPOCK feature layer for a single, disk-conditioned, full-system event clock."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

from checkpoint_archive import archive
from deep_clock import bounds,interval_nll
from system_clock import EDGES,SCHEMA,from_parent,pack


def read(paths):
    rows=[];receipts=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            z,l,p,s=[f[k] for k in ("series","local","pairs","system")]
            o,q=f["trios"],f["pair_offsets"]
            for i,m in enumerate(json.loads(str(f["meta"]))):
                m.update(series=z[o[i]:o[i+1]],local=l[o[i]:o[i+1]],pairs=p[q[i]:q[i+1]],system=s[i])
                rows.append(m)
            receipts.append(json.loads(str(f["receipt"])))
    keys=[(r["seed"],r["layout"],r["members"],r["arm"]) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError("duplicate system or multiple time horizons for one initial state")
    return rows,receipts


def split(seed):
    # Keep every disk realization, force ablation and orbital sibling of the seed together.
    k=int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:4],"big")%10
    return "test" if k<2 else "validation" if k==2 else "train"


def batch_loss(model,rows,device):
    logs,logits=model(*pack(rows,device))
    y=torch.tensor([bounds(r["labels"]) for r in rows],device=device)
    loss=interval_nll(logs,y).mean()
    true=torch.tensor([r["pair"] for r in rows],device=device)
    valid=true>=0
    if valid.any():
        loss=loss+.45*F.cross_entropy(logits[valid],true[valid],reduction="sum")/len(rows)
    return loss


def simple_inputs(rows):
    return np.stack([np.r_[r["system"],r["pairs"][:,2:5].min(0),r["pairs"][:,3].mean(),r["local"][:,3:5].min()]
                     for r in rows])


def baseline(train,test):
    scaler=StandardScaler().fit(simple_inputs(train))
    x=scaler.transform(simple_inputs(train));xt=scaler.transform(simple_inputs(test))
    rows=[]
    for ix,edge in enumerate(EDGES):
        y=np.array([r["labels"][ix] for r in train])
        m=(y>=0)&np.array([r["horizon"]>=edge for r in train])
        if len(set(y[m]))==2:
            clf=LogisticRegression(max_iter=1000).fit(x[m],y[m]);rows.append(clf.predict_proba(xt)[:,1])
        else: rows.append(np.full(len(test),y[m].mean()))
    return np.stack(rows,axis=1)


def pack_batches(order,length):
    return [order[i:i+length] for i in range(0,len(order),length)]


@torch.no_grad()
def predictions(model,test):
    probs=[];picks=[]
    for batch in pack_batches(test,32):
        l,p=model(*pack(batch,"cpu"))
        probs.extend((-torch.expm1(l)).numpy())
        picks.extend(p.argmax(1).numpy().tolist())
    return np.stack(probs),np.array(picks)


def metrics(test,probs,base,pick):
    score={}
    for ix,edge in enumerate(EDGES):
        y=np.array([r["labels"][ix] for r in test]);in_horizon=np.array([r["horizon"]>=edge for r in test])
        layout=np.array([r["layout"] for r in test])
        for name,group in [("all",in_horizon),*[(a,in_horizon&(layout==a)) for a in sorted(set(layout))]]:
            m=group&(y>=0)
            if not m.any():continue
            loss=(probs[m,ix]-y[m])**2;ref=(base[m,ix]-y[m])**2
            group_ids=np.array([r["seed"] for r in test])[m]
            ids,idx=np.unique(group_ids,return_inverse=True)
            rng=np.random.default_rng(50+edge);draws=rng.integers(len(ids),size=(1500,len(ids)))
            counts=np.bincount(idx);sums=np.bincount(idx,weights=loss-ref)
            ci=np.quantile(sums[draws].sum(1)/counts[draws].sum(1),[.025,.975])
            score[f"{name}-{edge}"]=dict(known=int(m.sum()),unresolved=int(group.sum()-m.sum()),families=len(ids),
                events=int(y[m].sum()),mean_probability=float(probs[m,ix].mean()),brier=float(loss.mean()),
                simple_brier=float(ref.mean()),paired_difference_95=ci.tolist())
    truth=np.array([r["pair"] for r in test]);v=truth>=0
    geometrical=np.array([np.argmin(r["pairs"][:,3]) for r in test])
    score["named_pair"]=dict(known=int(v.sum()),top1=float((pick[v]==truth[v]).mean()),
                             smallest_apsidal_gap=float((geometrical[v]==truth[v]).mean()))
    return score


def train(args):
    rows,receipts=read(args.inputs)
    parent_sha=hashlib.sha256(args.parent.read_bytes()).hexdigest()
    if any(r["parent_sha256"]!=parent_sha for r in receipts):raise ValueError("cached features have a different parent")
    if any(r.get("role") not in (None,"train","validation") for r in rows):
        raise ValueError("actual Solar System and sealed synthetic test cannot enter training")
    sets={k:[r for r in rows if (r.get("role") or split(r["seed"]))==k] for k in ("train","validation","test")}
    torch.manual_seed(21805);rng=np.random.default_rng(21805);torch.set_num_threads(1)
    model=from_parent(args.parent)
    warm_sha=None
    if args.warm_start:
        warm=torch.load(args.warm_start,map_location="cpu",weights_only=True)
        if warm["schema"]!=SCHEMA or warm["parent_sha256"]!=parent_sha:raise ValueError("incompatible warm start")
        model.load_state_dict(warm["model"])
        warm_sha=hashlib.sha256(args.warm_start.read_bytes()).hexdigest()
    for group,key in (("trio","local"),("pair","pairs"),("system","system")):
        data=np.vstack([r[key] for r in sets["train"]])
        getattr(model,group+"_mean").copy_(torch.tensor(data.mean(0)))
        getattr(model,group+"_scale").copy_(torch.tensor(data.std(0).clip(1e-6)))
    model.encoder[:4].requires_grad_(False)
    old=model.encoder[4].weight.detach().clone()
    model.to(args.device)
    other=[p for name,p in model.named_parameters() if not name.startswith("encoder.")]
    opt=torch.optim.AdamW([dict(params=other,lr=.0012),dict(params=model.encoder[4].parameters(),lr=.00018)],weight_decay=.005)
    best=None;start=time.monotonic()
    for epoch in range(args.epochs):
        model.train()
        for ids in pack_batches(rng.permutation(len(sets["train"])),48):
            sample=[sets["train"][k] for k in ids]
            loss=batch_loss(model,sample,args.device)
            if not torch.isfinite(loss):raise ArithmeticError("non-finite system likelihood")
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()
        model.eval()
        with torch.no_grad():
            val=sum(float(batch_loss(model,b,args.device).cpu())*len(b) for b in pack_batches(sets["validation"],48))/len(sets["validation"])
        if best is None or val<best["loss"]:
            best=dict(epoch=epoch+1,loss=val,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                      optimizer=copy.deepcopy(opt.state_dict()),numpy_state=copy.deepcopy(rng.bit_generator.state))
        if epoch+1-best["epoch"]>=18:break
    model.cpu().load_state_dict(best["model"]);model.eval()
    test=sets["test"];probs,pairs=predictions(model,test);quick=baseline(sets["train"],test)
    root=args.output;root.mkdir(exist_ok=True,parents=True)
    # Per-family bounds describe physical input distributions, not performance guarantees.
    train_context=np.stack([r["system"] for r in sets["train"]])
    path=root/"system-clock.pt";tmp=path.with_suffix(".pending")
    giants=[r["outer_giant_ratio"] for r in sets["train"] if r.get("outer_giant_ratio") is not None]
    ratio_bounds=[min([1.35]+giants),max([2.7]+giants)]
    rock_masses=[];giant_masses=[]
    for row in sets["train"]:
        masses=10.**np.r_[row["local"][:,0],row["local"][-1,1:3]].astype(np.float64)
        rock_masses.extend(masses[:row["nrock"]]);giant_masses.extend(masses[row["nrock"]:])
    mass_bounds=[[float(min(group)),float(max(group))] for group in (rock_masses,giant_masses)]
    torch.save(dict(schema=SCHEMA,parent_sha256=parent_sha,model=best["model"],optimizer=best["optimizer"],
               rock_to_giant_ratio_bounds=ratio_bounds,named_q_bounds=mass_bounds,warm_start_sha256=warm_sha,
               epoch=best["epoch"],numpy_state=best["numpy_state"],domain_min=torch.tensor(train_context.min(0)),
               domain_max=torch.tensor(train_context.max(0)),sources=receipts),tmp)
    digest=archive(tmp).stem;tmp.replace(path)
    details=metrics(test,probs,quick,pairs)
    delta=float((model.encoder[4].weight.detach()-old).norm())
    report=dict(schema=SCHEMA,device=args.device,parent_sha256=parent_sha,warm_start_sha256=warm_sha,source=receipts,sha256=digest,
        samples={k:len(v) for k,v in sets.items()},independent_seeds={k:len({r["seed"] for r in v}) for k,v in sets.items()},
        best_epoch=best["epoch"],seconds=time.monotonic()-start,encoder_final_layer_l2_delta=delta,metrics=details)
    (root/"system-training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(root/"system-holdout.npz",seeds=[r["seed"] for r in test],layouts=[r["layout"] for r in test],
        members=[r["members"] for r in test],arm=[r["arm"] for r in test],horizon=[r["horizon"] for r in test],
        labels=[r["labels"] for r in test],pair_target=[r["pair"] for r in test],pair_pred=pairs,
        system_probability=probs,baseline_probability=quick)
    print(json.dumps({k:v for k,v in details.items() if k.startswith("all-") or k=="named_pair"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("parent",type=Path);p.add_argument("output",type=Path)
    p.add_argument("inputs",nargs="+",type=Path);p.add_argument("--device",choices=("mps","cpu"),default="cpu")
    p.add_argument("--warm-start",type=Path)
    p.add_argument("--epochs",type=int,default=100);train(p.parse_args())
