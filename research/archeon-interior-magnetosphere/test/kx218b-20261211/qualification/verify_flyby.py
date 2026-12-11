"""Confirm first-passage scores, tidal inventory and physical-unit inference after rollback."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtri
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from flyby_model import FlybyNet,probabilities
from kx218b import evaluate
from tidal_rubble import EARTH_MASS_KG,EARTH_RADIUS_KM,G_KM,apply


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(passage,row):
    j,k=row["pair"]
    masses=np.asarray(row["mass"]);star=passage["stellar_mass_msun"]*1.98847e30
    axis=passage["inner_axis_au"]*149597870.7
    scale=math.sqrt(G_KM*star/axis)
    giant={3} if row["family"]=="giant_rock" else {2,3} if row["family"]=="giant_giant" else set()
    bodies=[dict(id=str(i),kind="gas_giant" if i in giant else "rock",mass_kg=float(masses[i]*star),
                 radius_km=passage["radii"][i]*axis,birth_a_km=row["birth_hill"][i-1]*axis/np.cbrt(masses[i]/3),
                 material="gas_envelope" if i in giant else "differentiated_rock",gravity_model="spherical") for i in (j,k)]
    return dict(action="incoming_hill_pair",event=dict(bodies=bodies,star_mass_kg=star,draw_seed=21804,
                relative_position_km=(np.asarray(passage["relative_position"])*axis).tolist(),
                relative_velocity_km_s=(np.asarray(passage["relative_velocity"])*scale).tolist()))


def main(root,source):
    read=lambda n:json.loads((root/n).read_text())
    report=read("flyby-training.json");cal=read("rubble-calibration.json")
    weight=root/"flyby.pt";arch=root/"weight-archive"/(report["weights_sha256"]+".pt")
    assert sha(weight)==sha(arch)==report["weights_sha256"]
    ck=torch.load(arch,map_location="cpu",weights_only=True)
    model=FlybyNet();model.load_state_dict(ck["model"])
    with np.load(root/"flyby-holdout.npz") as a,torch.no_grad():
        x=torch.tensor(a["x"]);hit=a["contact"];ids=a["ids"]
        score=probabilities(model,x,x[:,1]).numpy()
        expected=report["metrics"]["all"]["brier"]
        assert abs(np.mean((score-hit)**2)-expected)<1e-6
        serves=np.all((a["x"]>=ck["minimum"].numpy()-1e-5)&(a["x"]<=ck["maximum"].numpy()+1e-5),axis=1)
        served_brier=float(np.mean((score[serves]-hit[serves])**2))
        ci=np.random.default_rng(21804).integers(len(ids),size=(2000,len(ids)))
        base=((a["x"][:,0]<=a["x"][:,1])!=hit).astype(float)
        delta=(score-hit)**2-base
        paired=np.quantile(delta[ci].mean(1),[.025,.975]).tolist()
    parent=root.parent/"contact-material-v3"
    old=json.loads((parent/"bundle.json").read_text())
    bundle=dict(version="0.4.0",parent="0.3.0",components={
        "clock":old["components"]["clock"],"material":dict(file="../contact-material-v3/material.pt",sha256=sha(parent/"material.pt")),
        "flyby":dict(file="flyby.pt",sha256=sha(weight)),
        "rubble_calibration":dict(file="rubble-calibration.json",sha256=sha(root/"rubble-calibration.json"))})
    path=root/"bundle.json";path.write_text(json.dumps(bundle,indent=2)+"\n")
    geometry={r["id"]:r for r in map(json.loads,(source/"fresh-passages.jsonl").read_text().splitlines()) if r["status"]=="qualified"}
    candidates=set(ids[serves])
    example=None
    score_idx={int(i):idx for idx,i in enumerate(ids)}
    for row in map(json.loads,(source/"fresh-nbody.jsonl").read_text().splitlines()):
        i=row["id"]
        if i not in candidates or i not in geometry or not geometry[i]["giant_rock"]:continue
        request=fixture(geometry[i],row)
        result=evaluate(path,request)
        if result["status"]=="sampled_exterior_flyby":
            assert abs(result["contact_probability"]-score[score_idx[i]])<2e-5
            assert result==evaluate(path,request) and result["geometry_source"]=="sampled_relative_orbit"
            assert result["tidal"]["status"]=="unvalidated_material_or_structure"
            example=request;break
    if example is None:raise ValueError("no restored giant-rock example")
    (root/"example-request.json").write_text(json.dumps(example,indent=2)+"\n")
    # Identical dimensionless passage in a spherical Earth/Jupiter potential.
    victim=dict(mass_kg=2000.*4*math.pi/3*(1000.**3),radius_km=1.,material="cohesionless_rubble",
                shape_family="Richardson_elongated",spin_alignment="prograde_aligned",spin_period_hours=6.,
                perigee_body_orientation_deg=38.)
    values=[]
    for mass,rad in ((1,1),(317.8,11.2)):
        host=dict(mass_kg=mass*EARTH_MASS_KG,radius_km=rad*EARTH_RADIUS_KM,gravity_model="spherical")
        response=apply(cal,host,victim,1.8*EARTH_RADIUS_KM*mass**(1/3),9*mass**(1/3))
        assert response["status"]=="conditional_rubble_estimate"
        assert abs(sum(response["mass_by_fate_kg"].values())/victim["mass_kg"]-1)<1e-12
        values.append(response["mass_by_fate_kg"]["largest_remnant"]/victim["mass_kg"])
    assert abs(values[0]-values[1])<1e-10
    assert cal["held_gridlines"]["perigee"]["mae"][0]<.1 and cal["held_gridlines"]["speed"]["mae"][0]<.1
    stage=dict(stage="kx218b-v0.4.0",parent="kx218b-v0.3.0",weights_sha256=sha(weight),bundle_sha256=sha(path),
               audit_doi=cal["source_doi"],source_pdf_sha256=cal["source_pdf_sha256"],reference_rows=cal["n"],
               heldout_all=len(ids),servable_heldout=int(serves.sum()),servable_brier=served_brier,
               paired_brier_delta_vs_conic_95=paired,similarity_only_earth_jupiter_remnant_delta=abs(values[0]-values[1]),
               verified_seeded_draw=True,differentiated_rock_mass_loss="unknown",flyby_training_source=report["inputs"])
    (root/"stage.json").write_text(json.dumps(stage,indent=2,allow_nan=False)+"\n");print(json.dumps(stage))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("source",type=Path)
    a=p.parse_args();main(a.root,a.source)
