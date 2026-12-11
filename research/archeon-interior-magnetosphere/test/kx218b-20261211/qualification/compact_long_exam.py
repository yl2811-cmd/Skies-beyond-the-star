"""Fit conditional post-256P risks from measured late endpoints without modifying the released early clock."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"ml_fork"))
from train_system_clock import read
from train_compact_whole import probs
from compact_whole_clock import correct,architecture_features,evaluate as early
from system_forecast import load_system_model,to_request
from registered_named_dynamics import original


def dataset(folder,role,model,ck):
    archive=[json.loads(s) for s in (folder/f"long-{role}.jsonl").open()]
    gold={r["seed"]:r["late"] for r in archive};raw={r["seed"]:r for r in map(json.loads,(folder/f"{role}.jsonl").read_text().splitlines())}
    cache,_=read([folder/(role+".npz")]);rows=[r for r in cache if r["seed"] in gold];unadjusted=probs(model,rows,"cpu")
    X=[];out=[]
    for r,p in zip(rows,unadjusted):
        features=architecture_features(to_request(raw[r["seed"]]));pc=correct(ck["hazard_adjust"],p[:4],features)[-1]
        X.append([logit(np.clip(pc,1e-5,1-1e-5)),*features]);out.append([r["labels"][3],*[(-1 if v is None else v) for v in gold[r["seed"]]]])
    return np.array(X),np.array(out),[r["seed"] for r in rows]


def fit(x,y,penalty):
    mu=x.mean(0);sd=x.std(0).clip(.01);z=(x-mu)/sd;co=[]
    for j in range(2):
        known=(y[:,j]==0)&(y[:,j+1]>=0);xx=z[known];yy=y[known,j+1]
        if len(xx)<3:raise ValueError("too few later survivors for a hazard interval")
        def obj(beta):
            u=beta[0]+xx@beta[1:]
            return (np.logaddexp(0,u)-yy*u).sum()+penalty*(beta[1:]@beta[1:])+.05*beta[0]**2
        r=minimize(obj,np.zeros(1+x.shape[1]),method="L-BFGS-B",bounds=[(-8,8)]+[(-4,4)]*x.shape[1])
        if not r.success:raise ArithmeticError("conditional hazard fit failed")
        co.append(r.x)
    return dict(mean=mu.tolist(),scale=sd.tolist(),coef=np.array(co).tolist())


def predict(par,x):
    w=np.array(par["coef"]);z=np.clip((x-np.asarray(par["mean"]))/np.asarray(par["scale"]),-5,5)
    h=expit(z@w[:,1:].T+w[:,0]);prior=expit(x[:,0])
    return 1-(1-prior[:,None])*np.cumprod(1-h,axis=1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("parent",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    torch.set_num_threads(1);net,ck=load_system_model(a.parent);tr,va,te=[dataset(a.folder,k,net,ck) for k in ("train","validation","test")]
    if set(tr[2])&set(te[2]) or set(va[2])&set(te[2]):raise ValueError("whole system overlap")
    opts=[]
    for penalty in (.5,2,8,32):
        pars=fit(*tr[:2],penalty);vp=predict(pars,va[0]);y=va[1][:,1:];good=y>=0
        opts.append((float(((vp[good]-y[good])**2).mean()),penalty,pars))
    _,penalty,pars=min(opts,key=lambda t:t[0]);pred=predict(pars,te[0]);rg=np.random.default_rng(2184096);stats={}
    for j,t in enumerate((1024,4096)):
        y=te[1][:,j+1];ok=y>=0;y=y[ok];v=pred[ok,j];bias=v-y;train=tr[1][:,j+1];freq=train[train>=0].mean()
        draw=rg.integers(len(y),size=(5000,len(y)));tail=.05/(2*2*2)
        ci=np.quantile(bias[draw].mean(1),[tail,1-tail]);delta=np.quantile((bias**2-(y-freq)**2)[draw].mean(1),[tail,1-tail]);issues=[]
        if min(y.sum(),len(y)-y.sum())<20:issues.append("insufficient positive or negative births")
        if abs(ci).max()>.08:issues.append("bias uncertainty")
        if delta[1]>.01:issues.append("Brier regression")
        if ok.mean()<.90:issues.append("reference completeness")
        stats[str(t)]=dict(scored=len(y),events=int(y.sum()),brier=float((bias**2).mean()),mean_risk=v.mean(),mean_measured=y.mean(),bias_ci=ci.tolist(),paired_ci=delta.tolist(),issues=issues)
    cfg,digest=original(ROOT/"results/archeon-transfer/opening-mass-range.json");forecast=early(net,ck,cfg,False)
    root=None
    if forecast["status"]=="whole_system_research_prediction":
        pc=forecast["cumulative_first_event_probability"][-1];x=np.r_[logit(np.clip(pc,1e-5,1-1e-5)),architecture_features(cfg)][None,:]
        root=predict(pars,x)[0].tolist()
    a.out.mkdir(exist_ok=True,parents=True);res=dict(parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest(),coefficients=pars,
        selected_l2=penalty,validation_candidates=[[v,k] for v,k,_ in opts],role_sizes=[len(z[0]) for z in (tr,va,te)],
        scores=stats,registered_named_only_diagnostic_at_1024_and_4096=root,opening_sha256=digest,
        scope="Inputs include only the parent clock and physical embryo geometry. The long sample uses independent spacings; actual correlated disks, the statistical field and additional forces remain outside this calibration.")
    (a.out/"long-system-clock.json").write_text(json.dumps(res,indent=2,allow_nan=False)+"\n");print(stats,root)
