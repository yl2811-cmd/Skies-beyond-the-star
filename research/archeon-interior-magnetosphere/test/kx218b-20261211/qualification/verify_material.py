"""Verify published-suite holdout scores and replay physical contact through the public entry."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ml_fork"))
from material_contact import G,M_EARTH_KG,contact_features,resolve
from kx218b import evaluate
from sph_outcomes import TABLE_SHA,read_table,settle_fractions


def contact_config(row):
    logm,logg,z1,z2,logv,sina=row["x"]
    mass=10**logm;gamma=np.exp(logg)
    bodies=[dict(id=n,mass_earth=m,core_fraction=z,material="differentiated_iron_silicate",spin_rad_s=0,
                radius_km=(3*m*M_EARTH_KG/(4*np.pi*4300))**(1/3)/1000)
            for n,m,z in (("target",mass,z1),("impactor",mass*gamma,z2))]
    surface=sum(r["radius_km"] for r in bodies)
    speed=np.exp(logv)*np.sqrt(2*G*mass*(1+gamma)*M_EARTH_KG/(surface*1000))/1000
    return dict(bodies=bodies,relative_position_km=[surface,0.,0.],
                relative_velocity_km_s=[-speed*np.sqrt(1.-sina**2),speed*sina,0.],draw_seed=21803,
                geometry_source="integrated_relative_state",explicit_mass_earth=.01)


def verify(root,table):
    report=json.loads((root/"material-training.json").read_text())
    weights=root/"material.pt";archive=root/"weight-archive"/(report["weights_sha256"]+".pt")
    for p in (weights,archive):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==report["weights_sha256"]
    rows=read_table(table)
    cases=[r for r in rows if r["key"][0]=="lhs_250"]
    with np.load(root/"material-holdout.npz") as a:
        assert np.array_equal(a["case_id"],[r["key"][1] for r in cases])
        expected=[r["fractions"] for r in cases]
        np.testing.assert_allclose(a["truth"],expected,atol=3e-8)
        measured=np.mean(abs(a["mean"]-expected),axis=0)
        np.testing.assert_allclose(measured,report["all_test"]["mae_total_mass_fraction"],rtol=1e-5)
        chosen=next(i for i,ok in enumerate(a["support"]) if ok and .04<cases[i]["fractions"][2]<.4)
    event=contact_config(cases[chosen])
    p=resolve(event,archive)
    assert p["status"]=="sph_first_contact" and abs(p["ledger"]["material_residual"])<1e-12
    np.testing.assert_allclose(p["geometry"]["x"],cases[chosen]["x"],atol=2e-8)
    assert p==resolve(event,weights)
    assert resolve(dict(event,bodies=[dict(b,material="gas_envelope") for b in event["bodies"]]),weights)["status"]=="material_outside_sph_table"
    outgoing=dict(event,relative_velocity_km_s=(-np.array(event["relative_velocity_km_s"])).tolist())
    assert contact_features(outgoing)["status"]=="outgoing_or_tangent"
    ledger=settle_fractions(1.,[.6,.2,.2],.05,[.12,.04,.02])
    assert [b["kind"] for b in ledger["bodies"]]==["largest","runner","resolved_fragment"]
    assert math.isclose(ledger["field_mass"],.08) and ledger["unresolved_size_distribution_mass"]==0
    assert settle_fractions(1.,[.6,.2,.2],.05)["unresolved_size_distribution_mass"]>.19
    try: settle_fractions(1.,[.6,.2,.2],.05,[.21])
    except ValueError: pass
    else:raise AssertionError("unfunded fragment accepted")
    (root/"example-contact.json").write_text(json.dumps(event,indent=2)+"\n")
    clock=root.parent/"long-clock-v2"/"deep-clock.pt"
    clock_sha=hashlib.sha256(clock.read_bytes()).hexdigest()
    if clock_sha!=json.loads((clock.parent/"stage.json").read_text())["weights_sha256"]:
        raise ValueError("parent checkpoint differs from v0.2 release")
    bundle=dict(version="0.3.0",parent="0.2.0",components=dict(
        clock=dict(file="../long-clock-v2/deep-clock.pt",sha256=clock_sha),
        material=dict(file="material.pt",sha256=report["weights_sha256"])))
    manifest=root/"bundle.json"
    manifest.write_text(json.dumps(bundle,indent=2)+"\n")
    request=dict(action="physical_contact",event=event)
    if evaluate(manifest,request)!=p:raise ValueError("material path failed through bundle")
    clock_example=json.loads((Path(__file__).parent/"example-trio.json").read_text())
    if evaluate(manifest,dict(action="first_hill",system=clock_example))["status"]!="expanded_domain_experiment":
        raise ValueError("clock path failed through bundle")
    (root/"example-request.json").write_text(json.dumps(request,indent=2)+"\n")
    receipt=dict(stage="kx218b-v0.3.0",parent="kx218b-v0.2.0",scope="first physical contact in the published iron/silicate suite",
                 source_sha256=TABLE_SHA,weights_sha256=report["weights_sha256"],heldout_suite="lhs_250",
                 crosschecked_rows=len(cases),replayed_case=cases[chosen]["key"],ledger=p["ledger"],
                 fragment_promotion_test=True,unresolved_debris_separate=True,parent_clock_sha256=clock_sha,
                 bundle_public_paths_verified=True,model_type="new SPH material head accompanying SPOCK clock")
    (root/"stage.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(measured)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("table",type=Path)
    a=p.parse_args();verify(a.root,a.table)
