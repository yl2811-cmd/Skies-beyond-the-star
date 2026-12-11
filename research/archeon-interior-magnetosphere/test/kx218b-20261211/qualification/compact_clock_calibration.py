"""Calibrate conditional hazards on fresh direct labels and test both spacing laws without fitting registered Archeon."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"ml_fork"))
from compact_whole_clock import architecture_features,correct,log_hazard
from system_clock import pack
from system_forecast import load_system_model,to_request
from system_inputs import system_inputs


def prepare(path,target,parent):
    model,_=load_system_model(parent);ids=[];y=[];risk=[];x=[];system=[];families=[]
    for r in map(json.loads,path.read_text().splitlines()):
        rec=r["records"].get("active")
        if not rec or rec["known_any"][0]!=0:continue
        xx,local,pairs,s=system_inputs(r,True)
        with torch.no_grad():
            z=model.prepare_series(torch.tensor(xx)).numpy()
            logs,_=model(*pack([dict(series=z,local=local,pairs=pairs,system=s)],"cpu"))
        ids.append(r["seed"]);y.append([-1 if v is None else v for v in rec["known_any"][1:5]])
        risk.append((-torch.expm1(logs[0]))[:4].numpy());x.append(architecture_features(to_request(r)));system.append(s)
        families.append(r.get("sampling_family",r["role"]))
    np.savez_compressed(target,seed=ids,y=y,risk=risk,x=x,system=system,family=families,
                        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    print(target,len(ids))


def fit(x,risk,y,penalty):
    mu=x.mean(0);sigma=x.std(0).clip(1e-4);z=np.clip((x-mu)/sigma,-4,4);old=log_hazard(risk)
    keep=(np.c_[np.zeros(len(y)),y[:,:-1]]==0)&(y>=0)
    def loss(b):
        eta=old*(1+b[4])+b[None,:4]+(z@b[5:])[:,None]
        l=np.logaddexp(0.,eta)-y*eta
        return l[keep].sum()+penalty*((b[:4]**2).sum()*.4+(b[4:]**2).sum())
    opt=minimize(loss,np.zeros(9),method="L-BFGS-B",bounds=[(-2.5,2.5)]*4+[(-.55,1.0)]+[(-1.5,1.5)]*4)
    if not opt.success:raise ArithmeticError("compact calibration did not converge")
    return dict(coefficients=opt.x.tolist(),mean=mu.tolist(),scale=sigma.tolist())


def results(ids,y,pp,base,mask):
    rg=np.random.default_rng(2184134);tail=.05/(2*4*3);scores={}
    for k,t in enumerate((4,16,64,256)):
        good=(y[:,k]>=0);ok=good&mask;truth=y[ok,k];p=pp[ok,k];n=len(p);e=p-truth;brier=e**2
        if n<2:scores[str(t)]=dict(passed=False,issues=["no adequate support"]);continue
        idx=rg.integers(n,size=(5000,n));bi=np.quantile(e[idx].mean(1),[tail,1-tail]);de=np.quantile((brier-(truth-base[k])**2)[idx].mean(1),[tail,1-tail])
        issues=[]
        if n<64 or n/good.sum()<.90:issues.append("public coverage")
        if good.mean()<.90:issues.append("reference completeness")
        if max(abs(bi))>.08:issues.append("bias uncertainty")
        if de[1]>.01:issues.append("Brier regression")
        if min(truth.sum(),n-truth.sum())<20:issues.append("positive or negative count")
        scores[str(t)]=dict(passed=not issues,issues=issues,n=n,events=int(truth.sum()),observed=float(truth.mean()),predicted=float(p.mean()),brier=float(brier.mean()),bias_ci=bi.tolist(),paired_brier_ci=de.tolist())
    return scores


def train(folder,parent,out):
    with np.load(folder/"calibration-raw.npz") as f:x,risk,y,ids,systems=[f[k] for k in ("x","risk","y","seed","system")]
    with np.load(folder/"confirmation-raw.npz") as f:xt,pt,yt,ite,st,types=[f[k] for k in ("x","risk","y","seed","system","family")]
    if set(ids)&set(ite):raise ValueError("new compact cohorts overlap")
    folds=ids%5;choices=[]
    for penalty in (1.,4.,16.,64.):
        loss=[]
        for f in range(5):
            take=folds!=f;par=fit(x[take],risk[take],y[take],penalty)
            p=np.array([correct(par,v,z) for v,z in zip(risk[~take],x[~take])]);t=y[~take]
            loss.extend(((p-t)[t>=0]**2).tolist())
        choices.append((float(np.mean(loss)),penalty))
    par=fit(x,risk,y,min(choices)[1]);pred=np.array([correct(par,v,z) for v,z in zip(pt,xt)])
    ck=torch.load(parent,map_location="cpu",weights_only=True)
    lo=np.minimum(ck["domain_min"].numpy(),systems.min(0));hi=np.maximum(ck["domain_max"].numpy(),systems.max(0));tol=1e-6+1e-5*np.maximum(abs(lo),abs(hi))
    supported=np.all((st>=lo-tol)&(st<=hi+tol),axis=1)
    base=np.array([y[:,k][y[:,k]>=0].mean() for k in range(4)])
    scores={str(kind):results(ite[types==kind],yt[types==kind],pred[types==kind],base,supported[types==kind]) for kind in np.unique(types)}
    passed=[t for t in (4,16,64,256) if all(s[str(t)]["passed"] for s in scores.values())]
    out.mkdir(exist_ok=True,parents=True);dest=out/"calibrated-compact-system.pt"
    ck.update(hazard_adjust=par,domain_min=torch.tensor(lo),domain_max=torch.tensor(hi),qualified_edges=passed,calibration_parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    torch.save(ck,dest);r=dict(parent_sha256=ck["calibration_parent_sha256"],model_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),heldout=scores,
        original_unadjusted={str(k):results(ite[types==k],yt[types==k],pt[types==k],base,supported[types==k]) for k in np.unique(types)},
        calibration_after_context=len(ids),confirmation_after_context=len(ite),qualified_across_both=passed,validation_penalty=min(choices)[1],cross_validation=choices)
    (out/"mixed-cohort-exam.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n");print(passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=("prepare","train"));p.add_argument("input",type=Path);p.add_argument("parent",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    torch.set_num_threads(1)
    if a.mode=="prepare":prepare(a.input,a.out,a.parent)
    else:train(a.input,a.parent,a.out)
