"""Independently recompute the label audit, selected Brier scores and public restore tests."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from deep_clock import LATE_EDGES,SHORT_EDGES,bounds,interval_nll
from predict_deep_clock import forecast,load_model
from orbit_pilot import new_sim


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def make_request(row):
    sim=new_sim(row["mass"],row["cartesian"])
    bodies=[]
    for i,p in enumerate(list(sim.particles)[1:]):
        o=p.orbit(primary=sim.particles[0])
        bodies.append(dict(id=str(i+1),mass_msun=p.m,a_au=o.a,e=o.e,inc_rad=o.inc,
                           omega_rad=o.omega,node_rad=o.Omega,M_rad=o.M))
    return dict(star_mass_msun=1,bodies=bodies)


def audit(root):
    report=json.loads((root/"deep-training.json").read_text())
    sfile=root/"deep-clock.pt";archived=root/"weight-archive"/(report["weights_sha256"]+".pt")
    if sha(sfile)!=sha(archived) or sha(sfile)!=report["weights_sha256"]:raise ValueError("checkpoint verification failed")
    strict=lines(ROOT/"results/orbit-pilot-v1/long-tight.jsonl")
    native=lines(root/"crosscheck-64.jsonl")
    cross=[]
    for r,s in zip(native,strict,strict=True):
        if r["id"]!=s["id"] or r["cartesian"]!=s["cartesian"]: raise ValueError("unmatched audit birth")
        if s["mask"]["first_hill"]:
            for h,v in zip(r["edges"],r["known_entry"],strict=True):
                if v is not None: cross.append(v==int(s["pair"] is not None and s["observed_periods"]<=h))
    if not all(cross): raise ValueError("dual clock disagrees with qualified DOP853 control")
    far=lines(root/"compact-wide-16384.jsonl")
    ref=lines(root/"precision-16384.jsonl");by_id={r["id"]:r for r in far}
    bin_agree=[]
    for s in ref:
        r=by_id[s["id"]]
        if s["strict_event"]=="inside_at_birth": continue
        for h,v in zip(r["edges"],r["known_entry"],strict=True):
            if v is not None:
                bin_agree.append(v==int(s["strict_event"]=="hill_entry" and s["strict_time"]<=h))
    model=load_model(archived)
    raw=np.load(root/"transfer-predictions.npz",allow_pickle=False)
    frozen=np.load(root/"frozen-predictions.npz",allow_pickle=False)
    scratch=np.load(root/"scratch-predictions.npz",allow_pickle=False)
    with np.load(root/"early.npz",allow_pickle=False) as data:
        ids=data["ids"]; test=data["split"]=="test"
        assert np.array_equal(ids[test],raw["ids"])
        assert np.array_equal(raw["ids"],frozen["ids"]) and np.array_equal(raw["ids"],scratch["ids"])
        # The two giant-rock geometries sharing an inner birth stay together in resampling.
        cluster=np.where(data["families"][test]=="distant_giant",ids[test]-900000,ids[test])
        pairs={}
        for j,h in enumerate(SHORT_EDGES):
            y=data["y"][test,j]
            ok=(data["horizon"][test]>=h)&(y>=0)
            original=(raw["short"][ok,j]-y[ok])**2
            advertised=report["metrics"]["transfer"]["scores"]["all"][str(h)]["brier"]
            assert abs(float(original.mean())-advertised)<1e-6
            groups,inv=np.unique(cluster[ok],return_inverse=True)
            sizes=np.bincount(inv)
            rng=np.random.default_rng(21802)
            sample=rng.integers(len(groups),size=(1000,len(groups)))
            outcomes={}
            for label,other in (("frozen",frozen),("scratch",scratch)):
                delta=original-(other["short"][ok,j]-y[ok])**2
                sums=np.bincount(inv,weights=delta)
                draws=sums[sample].sum(1)/sizes[sample].sum(1)
                outcomes[label]=np.quantile(draws,[.025,.975]).tolist()
            pairs[str(h)]=outcomes
    matches=[]
    ext_ids={int(i):j for j,i in enumerate(raw["ids"])}
    for f in ("original","giant_rock","giant_giant","asteroid_planet","distant_giant"):
        row=next(r for r in far if r["family"]==f and r["id"] in ext_ids)
        result=forecast(model,make_request(row),"local")
        delta=max(abs(np.asarray(result["cumulative_probability"])-raw["short"][ext_ids[row["id"]]]))
        assert delta<3e-5,(f,delta)
        matches.append(float(delta))
    c=make_request(next(r for r in far if r["family"]=="giant_giant"))
    assert forecast(model,c,"published")["status"]=="outside_sampled_envelope"
    # Verify interval and right censor calculations at a hole: S(4)-S(64), and S(16).
    logs=torch.log(torch.tensor([[.8,.5,.3],[.8,.5,.3]]))
    val=interval_nll(logs,torch.tensor([bounds([0,-1,1]),bounds([0,0,-1])])).tolist()
    np.testing.assert_allclose(val,-np.log([.5,.5]),atol=1e-6)
    with np.load(root/"author-random.npz",allow_pickle=False) as pub:
        assert np.array_equal(pub["ids"],raw["external_ids"])
        for j,h in enumerate(np.log10(LATE_EDGES)):
            hit=(pub["times"]<9)&(pub["times"]<=h)
            brier=np.mean((raw["late"][:,j,None]-hit)**2)
            assert abs(float(brier)-report["metrics"]["transfer"]["scores"]["published_external"][str(int(10**h))]["brier"])<2e-6
    out=dict(stage="kx218b-v0.2.0",weights_sha256=sha(sfile),parent="kx218b-v0.1.0",
             transfer_source="SPOCK 2.1.1 DeepRegressor SWAG member 0 mean, encoder and late regressor",
             doi="10.5281/zenodo.5501473",local_context=1,local_max=16384,published_context=10000,
             published_max=10**9,dop_audit_1024=dict(comparisons=len(cross),disagreements=cross.count(False)),
             dop_audit_16384=dict(births=len(ref),strict_state_certified=sum(r["strict_certified"] for r in ref),
                                  raw_boundary_comparisons=len(bin_agree),raw_disagreements=bin_agree.count(False)),
             restore_max_delta=max(matches),censoring_unit_test=True,
             paired_brier_difference_95pct=pairs,inputs=report["sample_sha256"],
             references={p.name:sha(p) for p in sorted(root.glob("*.jsonl"))},scientific_status="research candidate")
    (root/"stage.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(json.dumps(out["dop_audit_16384"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    audit(p.parse_args().root)
