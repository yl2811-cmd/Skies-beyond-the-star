"""Evaluate four archived versions on common physical endpoints and fresh initial-condition families."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from deep_clock import SHORT_EDGES, context
from flyby_model import FlybyNet, geometry_inputs, probabilities
from hill_transfer import EDGES, HillModel, features
from kx218b import evaluate, weight
from orbit_pilot import new_sim
from predict_deep_clock import load_model
from predict_hill import predict
from solar_replay import IDS, build
from sph_outcomes import MaterialNet, read_table
from train_material import metrics, with_presence


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def intervals(values,groups):
    values,groups = np.asarray(values),np.asarray(groups)
    unique,indices = np.unique(groups,return_inverse=True)
    n = len(unique)
    total = np.bincount(indices,weights=values)
    count = np.bincount(indices)
    resamples = np.random.default_rng(21812).integers(n,size=(2000,n))
    return np.quantile(total[resamples].sum(1)/count[resamples].sum(1),[.025,.975]).tolist()


def score(p, y):
    return dict(n=len(y), events=int(y.sum()), mean_probability=float(p.mean()), brier=float(np.mean((p-y)**2)))


def config(sim, indices, names, star_mass=1.):
    bodies = []
    for i,name in zip(indices,names):
        p=sim.particles[i]
        o=p.orbit(primary=sim.particles[0])
        bodies.append(dict(id=name,a_au=o.a,mass_msun=p.m*star_mass/sim.particles[0].m,
                      e=o.e,inc_rad=o.inc,omega_rad=o.omega,node_rad=o.Omega,M_rad=o.M))
    return dict(star_mass_msun=star_mass,bodies=bodies)


@torch.no_grad()
def clocks(result, files):
    rows = sum([read_rows(p) for p in files],[])
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids)
    with np.load(result/"long-clock-v2/early.npz") as f:
        if set(f["ids"]).intersection(ids): raise ValueError("audit overlaps the old clock corpus")
    olddir=result/"orbit-pilot-v1"
    for old in ("orbits.jsonl","extension.jsonl"):
        if {r["id"] for r in read_rows(olddir/old)}.intersection(ids):
            raise ValueError("audit overlaps pilot trajectories")
    usable = [r for r in rows if r["known_entry"][0]==0]
    data1,data2,aux = [],[],[]
    for r in usable:
        m=np.asarray(r["mass"])
        args=(m,r["cartesian"],r["birth_hill"],r["inner_period"])
        data1.append(features(*args))
        x,a=context(*args);data2.append(x);aux.append(a)
    pilot=HillModel()
    pilot_file=olddir/"hill.pt"
    pilot.load_state_dict(torch.load(pilot_file,map_location="cpu",weights_only=True)["model"])
    pilot.eval()
    t1,_=pilot(torch.tensor(np.asarray(data1)))
    p1=(1-torch.cumprod(torch.sigmoid(-t1),dim=1)).numpy()
    bundle3=result/"contact-material-v3/bundle.json"
    bundle4=result/"relative-flyby-v4/bundle.json"
    long_file=weight(bundle3,"clock")
    for p in [weight(bundle4,"clock"),result/"long-clock-v2/deep-clock.pt"]:
        if sha(p)!=sha(long_file): raise ValueError("v2-v4 action changed")
    model=load_model(long_file)
    log_s,_=model.local(torch.tensor(np.asarray(data2)),torch.tensor(np.asarray(aux)))
    p2=(-torch.expm1(log_s)).numpy()
    families=np.array([r["family"] for r in usable])
    groups=np.array([r["index"] for r in usable])
    detail={}
    for edge in SHORT_EDGES:
        if edge not in rows[0]["edges"]: continue
        y=np.array([r["known_entry"][r["edges"].index(edge)] for r in usable],dtype=float)
        probs=p2[:,list(SHORT_EDGES).index(edge)]
        for family in ("all","shared_compact",*np.unique(families)):
            mask=np.isfinite(y)
            if family=="shared_compact": mask &= families!="distant_giant"
            elif family!="all": mask &= families==family
            if not mask.any(): continue
            summary=dict(v2_to_v4=score(probs[mask],y[mask]))
            if edge in EDGES and family not in ("all","distant_giant"):
                pp=p1[mask,EDGES.index(edge)]
                summary["v1"]=score(pp,y[mask])
                diff=(probs[mask]-y[mask])**2-(pp-y[mask])**2
                summary["v2_minus_v1_brier"]=float(diff.mean())
                summary["paired_95"]=intervals(diff,groups[mask])
            detail[f"{family}-{edge}"]=summary
    return dict(source={p.name:sha(p) for p in files},all_births=len(rows),usable_after_1P=len(usable),
                known_early=sum(r["known_entry"][0]==1 for r in rows),
                unresolved_at_1P=sum(r["known_entry"][0] is None for r in rows),
                pilot_sha256=sha(pilot_file),shared_v2_v3_v4_sha256=sha(long_file),scores=detail)


@torch.no_grad()
def material(result):
    path=result/"contact-material-v3/bundle.json"
    archive=weight(path,"material")
    assert sha(archive)==sha(weight(result/"relative-flyby-v4/bundle.json","material"))
    ck=torch.load(archive,map_location="cpu",weights_only=True)
    model=MaterialNet();model.load_state_dict(ck["model"]);model.eval()
    rows=[r for r in read_table(result/"orbit-pilot-v1/psjad2178t2_mrt.txt") if r["key"][0]=="lhs_250"]
    x=torch.tensor(np.array([r["x"] for r in rows]),dtype=torch.float32)
    truth=np.array([r["fractions"] for r in rows])
    fractions,gate,_=model(x)
    pred=with_presence(fractions,gate.sigmoid()).numpy()
    z=(x-model.mean)/model.scale;support=ck["support_examples"]
    served=((z>=support.amin(0))&(z<=support.amax(0))).all(1)&(torch.cdist(z,support).kthvalue(8).values<=ck["support_radius"])
    served=served.numpy()
    regime=np.array([r["regime"] for r in rows])
    return dict(source="Emsenhuber et al. first-contact LHS250 held out at the original training",
                n=len(truth),served=int(served.sum()),sha256=sha(archive),
                all=metrics(pred,truth),in_domain=metrics(pred[served],truth[served]),
                by_published_regime={str(k):metrics(pred[regime==k],truth[regime==k]) for k in sorted(set(regime))})


@torch.no_grad()
def flyby(result):
    root=result/"relative-flyby-v4"
    archive=weight(root/"bundle.json","flyby")
    ck=torch.load(archive,map_location="cpu",weights_only=True)
    model=FlybyNet();model.load_state_dict(ck["model"]);model.eval()
    source=result/"flyby-reference-v1/version-audit-passages.jsonl"
    candidates=read_rows(source)
    for old in ("natural-passages.jsonl","fresh-passages.jsonl"):
        if {r["id"] for r in candidates}.intersection(r["id"] for r in read_rows(source.parent/old)):
            raise ValueError("flyby audit overlaps training source")
    rows=[r for r in candidates if r["status"]=="qualified"]
    x=torch.tensor(np.stack([geometry_inputs(r["relative_position"],r["relative_velocity"],r["mu"],r["hill"],
                                   r["surface"],r["pair_mass_ratio"],r["giant_rock"]) for r in rows]))
    cut=x[:,1];p=probabilities(model,x,cut).numpy()
    hit=np.array([r["event"]=="surface_contact" for r in rows])
    naive=(x[:,0]<=cut).numpy()
    cdf=probabilities(model,x,torch.tensor([np.log(r["event_distance"]/r["hill"]) for r in rows],dtype=x.dtype)).numpy()
    pit=(cdf-p)/np.maximum(1-p,1e-8)
    giant=np.array([r["giant_rock"] for r in rows])
    served=((x>=ck["minimum"]-1e-5)&(x<=ck["maximum"]+1e-5)).all(1).numpy()
    metrics_by_group={}
    for name,mask in (("served",served),("giant_rock",served&giant),("other",served&~giant)):
        d=(p[mask]-hit[mask])**2-(naive[mask]!=hit[mask])
        ext=mask&~hit
        metrics_by_group[name]=dict(**score(p[mask],hit[mask]),conic_brier=float((naive[mask]!=hit[mask]).mean()),
            paired_95=intervals(d,np.arange(len(d))),exterior_n=int(ext.sum()),
            coverage80=float(np.mean((pit[ext]>=.1)&(pit[ext]<=.9))))
    return dict(geometry_source_sha256=sha(source),weights_sha256=sha(archive),incoming=len(candidates),
                qualified=len(rows),served=int(served.sum()),scores=metrics_by_group)


def solar(result):
    exam=json.loads((result/"solar-benchmark-v1/de440s.json").read_text())
    sim,_=build(exam,"ias15")
    cfg=config(sim,range(1,9),[exam["names"][str(i)] for i in IDS[1:]])
    pilot=result/"orbit-pilot-v1/hill.pt"
    manifest=result/"relative-flyby-v4/bundle.json"
    receipts=[]
    for k in range(6):
        subset=dict(cfg,bodies=cfg["bodies"][k:k+3])
        receipts.append(dict(ids=[r["id"] for r in subset["bodies"]],v1=predict(subset,pilot)["status"],
                      v2_to_v4=evaluate(manifest,dict(action="first_hill",system=subset))["status"]))
    return dict(actual_8_body_orbits_predicted=0,slices=receipts,
                meaning="screening isolated adjacent trios only; none is a whole-system state forecast")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("output",type=Path)
    target=a.parse_args().output
    r=ROOT/"results";extended=r/"extended-clock-reference"
    torch.set_num_threads(1)
    report=dict(clocks=clocks(r,[extended/"four-version-blind-1024.jsonl",extended/"four-version-wide-blind-1024.jsonl"]),
                material=material(r),flyby=flyby(r),solar=solar(r))
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
