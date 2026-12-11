"""Transfer the v0.3 rock encoder to the Timpe SPH simulations and test two independent published suites."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from checkpoint_archive import archive
from rotating_impact import COMMIT,FE_TOLERANCE,PARTICLE_FLOOR,SCHEMA,TABLES,RotatingImpact,tables
from sph_outcomes import MaterialNet


def arrays(rows,device):
    return {k:torch.as_tensor(np.stack([r[k] for r in rows]),device=device,
                 dtype=torch.float32 if k in ("x","m","fe","initial_fe","period_h") else None)
            for k in ("x","m","fe","initial_fe","period_h","mass_ok","fe_ok","spin_ok","count")}


def objective(model,db,ix):
    x,cm,m,fe,spin,n=[db[k][ix] for k in ("x","initial_fe","m","fe","period_h","count")]
    mask,chem,rot=[db[k][ix] for k in ("mass_ok","fe_ok","spin_ok")]
    logits,mp,fp,logq=model(x,cm);ids=torch.arange(len(ix),device=x.device)
    est=mp[ids,n];iron=fp[ids,n]
    # Spin targets are absent for disrupted bodies and poorly resolved remnants.
    y=torch.nan_to_num(spin,nan=1.).clamp_min(1e-4).log()
    error=y[:,:,None]-logq
    levels=torch.tensor([.1,.5,.9],device=x.device)
    pin=torch.maximum(levels*error,(levels-1)*error)
    count_loss=F.cross_entropy(logits,n)
    return (count_loss+8*((est-m).abs()*mask[:,None]).sum()/(3*mask.sum()).clamp_min(1)
            +8*((iron-fe).abs()*chem[:,None]).sum()/(3*chem.sum()).clamp_min(1)
            +2*(pin*rot[:,:,None]).sum()/(3*rot.sum()).clamp_min(1))


@torch.no_grad()
def scores(model,db):
    count,mass,fe,spin=model(db["x"],db["initial_fe"])
    prob=count.softmax(1);mean=lambda a:(a*prob[:,:,None]).sum(1).numpy()
    return prob.numpy(),mean(mass),mean(fe),spin.numpy()


def evaluation(rows,ids,p,m,f,q,width,tree,train,X):
    rows=[rows[i] for i in ids];n=np.array([r["count"] for r in rows])
    mr=np.array([r["mass_ok"] for r in rows]);chem=np.array([r["fe_ok"] for r in rows])
    targets=np.stack([r["m"] for r in rows]);irons=np.stack([r["fe"] for r in rows])
    bins=p[ids].argmax(1);periods=np.stack([r["period_h"] for r in rows])
    mask=np.stack([r["spin_ok"] for r in rows]);out={}
    neigh=tree.query(X[ids],k=12)[1]
    for j,name in enumerate(("largest","second")):
        idx=mask[:,j];logs=np.log(periods[idx,j]);qs=q[ids][idx,j]
        low,mid,high=qs.T
        neigh_period=np.array([[train[k]["period_h"][j] if train[k]["spin_ok"][j] else np.nan for k in ks]
                               for ks in neigh[idx]])
        usable=np.isfinite(neigh_period).any(1)
        klog=np.log(np.nanmedian(neigh_period[usable],axis=1))
        item=dict(n=int(idx.sum()),median_absolute_log_error=float(np.median(np.abs(mid-logs))),
                  median_factor_error=float(np.exp(np.median(np.abs(mid-logs)))),
                  coverage80=float(np.mean((logs>=low-width[j])&(logs<=high+width[j]))),
                  median_interval_factor=float(np.median(np.exp(high-low+2*width[j]))),
                  knn_n=int(usable.sum()),knn_median_factor_error=float(np.exp(np.median(np.abs(klog-logs[usable])))),
                  model_factor_on_same_knn_cases=float(np.exp(np.median(np.abs(mid[usable]-logs[usable])))))
        if j==0:
            perfect=np.array([r["perfect_omega"] for r in rows])[idx]
            valid=np.isfinite(perfect)&(perfect>0)
            item["perfect_merger_median_factor_error"]=float(np.exp(np.median(abs(np.log(2*np.pi/(3600*perfect[valid]))-logs[valid]))))
        out[name]=item
    return dict(n=len(rows),reranked_by_measured_mass=sum(r["reranked"] for r in rows),
        count_accuracy=float(np.mean(bins==n)),count_confusion=np.bincount(3*n+bins,minlength=9).reshape(3,3).tolist(),
        closed_mass_n=int(mr.sum()),mass_mae_input_fraction=np.abs(m[ids][mr]-targets[mr]).mean(0).tolist(),
        scored_iron_n=int(chem.sum()),iron_mae_input_fraction=np.abs(f[ids][chem]-irons[chem]).mean(0).tolist(),
        unfiltered_iron_closure_quantiles=np.quantile([r["closure"] for r in rows],[.5,.9,.99]).tolist(),
        spin=out)


def main(a):
    start=time.monotonic();rows=tables(a.tables);torch.set_num_threads(1)
    torch.manual_seed(21806);rng=np.random.default_rng(21806)
    samp=np.array([r["suite"] for r in rows]);uid=np.array([r["id"] for r in rows])
    group=np.array([int.from_bytes(hashlib.sha256(v.encode()).digest()[:4],"big")%10 for v in uid])
    train=np.flatnonzero((samp=="12D_LHS10K")&(group>=2))
    val=np.flatnonzero((samp=="12D_LHS10K")&(group==1));cal=np.flatnonzero((samp=="12D_LHS10K")&(group==0))
    model=RotatingImpact();old=MaterialNet()
    old.load_state_dict(torch.load(a.parent,map_location="cpu",weights_only=True)["model"])
    model.rock_layers.load_state_dict(old.layers.state_dict());model.rock_mean.copy_(old.mean);model.rock_scale.copy_(old.scale)
    model.rock_layers[:4].requires_grad_(False)
    data=arrays(rows,a.device);model.to(a.device)
    model.mean.copy_(data["x"][train].mean(0));model.scale.copy_(data["x"][train].std(0).clamp_min(1e-6))
    opt=torch.optim.AdamW([dict(params=[p for n,p in model.named_parameters() if not n.startswith("rock_layers.")],lr=.0014),
                          dict(params=model.rock_layers[4:].parameters(),lr=.00025)],weight_decay=.002)
    best=None
    for epoch in range(a.epochs):
        model.train()
        for ix in np.array_split(rng.permutation(train),math.ceil(len(train)/128)):
            loss=objective(model,data,ix)
            if not torch.isfinite(loss):raise ValueError("non-finite SPH likelihood")
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
        with torch.no_grad():
            ll=float(objective(model.eval(),data,val).cpu())
        if best is None or ll<best["loss"]:
            best=dict(epoch=epoch+1,loss=ll,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                      optimizer=copy.deepcopy(opt.state_dict()),numpy_state=copy.deepcopy(rng.bit_generator.state))
        if epoch+1-best["epoch"]>22:break
    model.cpu().load_state_dict(best["model"]);model.eval();db=arrays(rows,"cpu")
    p,m,f,q=scores(model,db)
    width=[]
    for j in range(2):
        mask=db["spin_ok"][cal,j].numpy();ls=np.log(db["period_h"][cal,j].numpy()[mask])
        nonconform=np.maximum(q[cal,j,0][mask]-ls,ls-q[cal,j,2][mask])
        prob=min(1.,math.ceil((len(ls)+1)*.8)/len(ls));width.append(max(0.,float(np.quantile(nonconform,prob,method="higher"))))
    X=((db["x"]-model.mean)/model.scale).numpy();tree=cKDTree(X[train]);tr=[rows[i] for i in train]
    metrics={k:evaluation(rows,np.flatnonzero(samp==k),p,m,f,q,width,tree,tr,X) for k in ("12D_LHS200","12D_LHS500")}
    a.output.mkdir(parents=True,exist_ok=True);path=a.output/"rotating.pt";tmp=path.with_suffix(".pending")
    parent_sha=hashlib.sha256(a.parent.read_bytes()).hexdigest()
    torch.save(dict(schema=SCHEMA,model=best["model"],optimizer=best["optimizer"],epoch=best["epoch"],
        numpy_state=best["numpy_state"],conformal_delta=torch.tensor(width),minimum=db["x"][train].amin(0),
        maximum=db["x"][train].amax(0),parent_sha256=parent_sha,sources=TABLES),tmp)
    digest=archive(tmp).stem;tmp.replace(path)
    test=np.flatnonzero(samp!="12D_LHS10K")
    np.savez_compressed(a.output/"rotating-holdout.npz",ids=uid[test],suite=samp[test],prob=p[test],mass=m[test],
                        iron=f[test],log_period_quantiles=q[test],conformal_delta=width)
    rep=dict(schema=SCHEMA,sha256=digest,parent_sha256=parent_sha,repository_commit=COMMIT,tables=TABLES,
             DOI="10.1186/s40668-020-00034-6",raw_data_DOI="10.5061/dryad.j6q573n94",
             rows=len(rows),train=len(train),val=len(val),calibration=len(cal),metrics=metrics,spin_label_min_particles=PARTICLE_FLOOR,
             iron_closure_label_budget=FE_TOLERANCE,conformal_log_expansion=width,device=a.device,epoch=best["epoch"],
             seconds=time.monotonic()-start,spin_pole_label="unavailable in all three author CSV files")
    (a.output/"rotating-training.json").write_text(json.dumps(rep,indent=2,allow_nan=False)+"\n");print(json.dumps(metrics))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("tables",type=Path);p.add_argument("parent",type=Path)
    p.add_argument("output",type=Path);p.add_argument("--device",choices=("mps","cpu"),default="cpu")
    p.add_argument("--epochs",type=int,default=140);main(p.parse_args())
