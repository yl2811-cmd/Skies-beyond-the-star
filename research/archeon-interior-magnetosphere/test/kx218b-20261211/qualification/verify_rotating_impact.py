"""Independent ranking audit, two-suite recalculation and replay of a physical-unit rotating impact."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from rotating_impact import RotatingImpact,predict,tables
from train_rotating_impact import arrays,evaluation,scores
from verify_system_clock import assemble


def event(row):
    x=row["x"].astype(float);mass=np.exp(x[0]);gamma=np.exp(x[1])
    bodies=[]
    for j,m in enumerate((mass/(1+gamma),mass*gamma/(1+gamma))):
        w,xs,ys,zs=x[6+4*j:10+4*j]
        bodies.append(dict(mass_earth=m,core_fraction=x[4+j],spin_rad_s=w/3600,
            spin_polar_deg=float(np.rad2deg(np.arccos(np.clip(zs/w,-1,1)))) if w>0 else 0.,
            spin_azimuth_deg=float(np.rad2deg(np.arctan2(ys,xs))) if w>0 else 0.))
    return dict(material="differentiated_iron_granite",angle_frame="timpe_encounter_plane",bodies=bodies,
                b_infinity_over_nonrotating_radius_sum=x[2],v_infinity_over_mutual_escape=np.exp(x[3]),draw_seed=21806)


def verify(folder,root):
    rows=tables(folder)
    uid=np.array([r["id"] for r in rows]);suite=np.array([r["suite"] for r in rows])
    test=suite!="12D_LHS10K"
    tr=(~test)&np.array([int.from_bytes(hashlib.sha256(v.encode()).digest()[:4],"big")%10>=2 for v in uid])
    if any(r["reranked"] for i,r in enumerate(rows) if tr[i]):raise ValueError("training source changed ranking")
    path=root/"rotating.pt";data=torch.load(path,map_location="cpu",weights_only=True)
    model=RotatingImpact();model.load_state_dict(data["model"]);model.eval()
    db=arrays(rows,"cpu");p,m,f,q=scores(model,db)
    with np.load(root/"rotating-holdout.npz") as hold:
        assert np.array_equal(hold["ids"],uid[test])
        for key,values in (("prob",p),("mass",m),("iron",f),("log_period_quantiles",q)):
            np.testing.assert_allclose(hold[key],values[test],atol=8e-6)
        width=hold["conformal_delta"].tolist()
    X=((db["x"]-model.mean)/model.scale).numpy();tree=cKDTree(X[tr]);train=[rows[i] for i in np.flatnonzero(tr)]
    metric={s:evaluation(rows,np.flatnonzero(suite==s),p,m,f,q,width,tree,train,X) for s in ("12D_LHS200","12D_LHS500")}
    report=json.loads((root/"rotating-training.json").read_text())
    if not (root/"as_printed_column_scores.json").exists():
        (root/"as_printed_column_scores.json").write_text(json.dumps(report["metrics"],indent=2)+"\n")
    report.update(metrics=metric,label_rank="rank the two clumps by measured mass, carrying all clump properties together")
    (root/"rotating-training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    archive=root/"weight-archive"/(digest+".pt")
    if archive.read_bytes()!=path.read_bytes():raise ValueError("archived spin weights differ")
    bundle=assemble(root.parent/"system-clock-v5/bundle.json",root,"0.6.0",dict(rotating_impact=path))
    from kx218b import evaluate
    n=0;maxerr=0.
    for i in np.flatnonzero(test):
        cfg=event(rows[i]);request=dict(action="rotating_impact",event=cfg)
        v=evaluate(bundle,request)
        if v["status"]!="conditional_rotating_sph":continue
        assert v==predict(cfg,archive) and v["spin_pole"]=="unmeasured"
        initial=sum(b["mass_earth"] for b in cfg["bodies"])
        fe=sum(b["mass_earth"]*b["core_fraction"] for b in cfg["bodies"])
        maxerr=max(maxerr,abs(sum(v["mass_earth"])-initial),abs(sum(v["iron_mass_earth"])-fe))
        if n==0:(root/"example-request.json").write_text(json.dumps(request,indent=2)+"\n")
        n+=1
        if n==16:break
    assert n==16 and maxerr<1e-12
    rec=dict(version="0.6.0",sha256=digest,source_sha=report["repository_commit"],independent_test_samples=int(test.sum()),
             restored_events=n,mass_iron_residual_earth=maxerr,reranked_in_training=0,reported_unmeasured="spin_pole",
             reranked={k:v["reranked_by_measured_mass"] for k,v in metric.items()},released_for_production=False)
    (root/"stage.json").write_text(json.dumps(rec,indent=2)+"\n");print(json.dumps(rec))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("tables",type=Path)
    p.add_argument("root",type=Path);a=p.parse_args();torch.set_num_threads(1);verify(a.tables,a.root)
