"""Learn corrections to conservative secular eigenfrequencies using only converged synthetic sibling trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import Ridge

from secular_orbits import SCHEMA,canonical,mode_features,secular_basis


def slope(t,z,frequency):
    """Fit coherent modal phase against time after removing the known leading frequency."""
    residual=z*np.exp(-1j*frequency*t)
    phase=np.unwrap(np.angle(residual))
    w=np.abs(z)**2
    if np.mean(w)==0:return np.nan
    dt=t-np.average(t,weights=w)
    return frequency+(w*dt)@phase/(w@dt**2)


def labels(ref):
    meta=json.loads(str(ref["metadata"]));t=ref["time_years"]/meta["period_years"]
    orb=ref["orbits"];q=ref["mass"][1:];a=orb[0,:,0]
    freq,vec,_,root,_=secular_basis(a,q,orb[0])
    modes=np.einsum("cbm,tcb->tcm",vec,canonical(orb)*root)
    x=[];obs=[];ref_f=[];errors=[];mode_id=[];mask=[]
    positions=np.arange(len(t))
    for c in range(2):
        X=mode_features(a,q,orb[0],freq[c],vec[c],c)
        for j,f in enumerate(freq[c]):
            z=modes[:,c,j]
            good=(len(t)>=120 and (t[-1]-t[0])*abs(f)>=1. and
                  np.sqrt(np.mean(abs(z)**2)/np.sum(root**2))>.0002)
            if good:
                obs_f=slope(t,z,f)
                halves=[slope(t[p],z[p],f) for p in (positions[:len(t)//2],positions[len(t)//2:])]
                er=abs(halves[0]-halves[1])*.5
                good=np.isfinite(obs_f+er) and .5<obs_f/f<1.8 and er<.12*abs(f)
            else:obs_f=er=np.nan
            x.append(X[j]);obs.append(obs_f);ref_f.append(f);errors.append(er);mode_id.append((c,j));mask.append(good)
    return np.array(x),np.array(obs),np.array(ref_f),np.array(errors),np.array(mask)


def cohort(folder,role,until,expected_count=None):
    examples=[];provenance={};rejected=0
    paths=sorted(folder.glob(f"{role}-*-64-{until}.npz"))
    if expected_count:
        recipe=json.loads((Path(__file__).resolve().parents[1]/"qualification/benchmark_v1/siblings.json").read_text())
        start=recipe["seed_sets"][role]["start"]
        paths=[]
        for seed in range(start,start+expected_count):
            p=folder/f"{role}-{seed}-64-{until}.npz";coarse=folder/f"{role}-{seed}-32-{until}.npz"
            if not (p.exists() and coarse.exists()):
                # A run stopped on a real encounter can legitimately have only an earlier checkpoint.
                flags=[]
                for steps in (32,64):
                    first=folder/f"{role}-{seed}-{steps}-10000.npz"
                    if first.exists():
                        with np.load(first) as f:flags.append(np.isfinite(f["first_overlap_year"]))
                if len(flags)==2 and any(flags):rejected+=1;continue
                raise ValueError(f"preselected {role} family {seed} is still pending")
            paths.append(p)
    for p in paths:
        counterpart=folder/p.name.replace(f"-64-{until}",f"-32-{until}")
        if not counterpart.exists():continue
        with np.load(p) as fine,np.load(counterpart) as coarse:
            meta=json.loads(str(fine["metadata"]));seed=meta["seed"]
            if meta["role"]!=role or role not in ("train","validation"):raise ValueError("exam in secular training")
            if np.isfinite(fine["first_overlap_year"]) or np.isfinite(coarse["first_overlap_year"]):rejected+=1;continue
            if max(np.max(np.abs(fine["relative_drift"])),np.max(np.abs(coarse["relative_drift"])))>2e-7:rejected+=1;continue
            assert np.array_equal(fine["initial_cart"],coarse["initial_cart"])
            x,obs,base,err,mask=labels(fine)
            _,oc,_,ec,mc=labels(coarse)
            valid=mask&mc&(abs(obs-oc)<.015*np.abs(base))
            for k in np.flatnonzero(valid):
                examples.append((seed,x[k],np.log(obs[k]/base[k]),base[k],obs[k],meta["period_years"]))
        for file in (p,counterpart):provenance[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    if not examples:raise ValueError(f"no qualified {role} modes yet")
    ids,X,Y,base,obs,yr=zip(*examples)
    return (np.asarray(ids),np.stack(X),np.asarray(Y),np.asarray(base),np.asarray(obs),np.asarray(yr)),provenance,rejected


def predict(data,X):
    z=(X-data["mean"])/data["scale"]
    return ((z@data["coef"]+data["intercept"])*data["shrink"]).clip(-.45,.45)


def train(folder,out,until,min_train,min_validation):
    tic=time.monotonic()
    (ids,X,y,base,obs,yr),train_refs,skip=cohort(folder,"train",until,min_train)
    (vi,V,v_y,v_base,v_obs,v_yr),val_refs,skip_v=cohort(folder,"validation",until,min_validation)
    if set(ids)&set(vi) or len(set(ids))<min_train*.8 or len(set(vi))<min_validation*.8:
        raise ValueError("insufficient independent train/validation families or overlapping seeds")
    mean=X.mean(0);scale=X.std(0).clip(1e-8);Z=(X-mean)/scale
    # Each birth counts equally even when it has more individually resolvable modes.
    unique,idx,counts=np.unique(ids,return_inverse=True,return_counts=True)
    wt=1/counts[idx];wt*=len(wt)/wt.sum()
    best=None
    for alpha in (1.,10.,100.,500.):
        reg=Ridge(alpha=alpha).fit(Z,y,sample_weight=wt)
        for shrink in (0.,.25,.5,.75,1.):
            data=dict(mean=mean,scale=scale,coef=reg.coef_,intercept=np.asarray(reg.intercept_),shrink=np.asarray(shrink))
            corr=predict(data,V)
            err=np.abs((v_base*np.exp(corr)-v_obs)/v_yr)*206264.806247
            score=np.mean([np.mean(np.minimum(err[vi==s],8.)) for s in set(vi)])
            if best is None or score<best[0]:best=(score,alpha,data)
    score,alpha,data=best
    baseline=np.abs((v_base-v_obs)/v_yr)*206264.806247
    out.mkdir(exist_ok=True,parents=True)
    path=out/"secular.npz"
    np.savez_compressed(path,**data,schema=SCHEMA)
    report=dict(schema=SCHEMA,method="ridge correction to canonical Laplace-Lagrange eigenfrequencies; held-out family validation",
        trained_on_real_solar=False,train_families=len(unique),val_families=len(set(vi)),train_modes=len(y),val_modes=len(v_y),
        excluded_train_families=skip,excluded_validation_families=skip_v,until_years=until,alpha=alpha,
        shrinkage=float(data["shrink"]),validation_mae_capped_8_arcsec_year=float(score),
        pure_theory_validation_mae_capped_8_arcsec_year=float(np.mean([np.mean(np.minimum(baseline[vi==s],8.)) for s in set(vi)])),
        source_sha256={**train_refs,**val_refs},sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seconds=time.monotonic()-tic)
    (out/"secular-training.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="source_sha256"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--until",type=int,default=100000);p.add_argument("--min-train",type=int,default=64)
    p.add_argument("--min-validation",type=int,default=16);a=p.parse_args()
    train(a.folder,a.output,a.until,a.min_train,a.min_validation)
