"""Evaluate the actual registered named-body birth as an explicit Newton-only intervention with the entire field removed."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"ml_fork"))
from kx218b import evaluate
from system_forecast import decode_system
from system_reference import track


def original(path):
    r=json.loads(path.read_text());c=dict(star=copy.deepcopy(r["star"]),bodies=r["physical_point_mass_input"]["bodies"],
        forces="newtonian",disk_members=[],disk_representation="individual")
    c["star"]["radius_au"]=c["star"]["radius_rsun"]*.00465047
    return c,r["opening_sha256"]


def test(bundle,path):
    cfg,digest=original(path);bounds=[(1e-20,.01)]*2;base,why=decode_system(cfg,bounds)
    if why:raise ValueError(why)
    truth={};tic=time.monotonic()
    for method in ("bs","ias15"):truth[method]=track(base,method,True,16384)
    seconds=time.monotonic()-tic
    out=evaluate(bundle,dict(action="whole_system_first_event",system=cfg))
    scaled=copy.deepcopy(cfg);factor=1/cfg["star"]["mass_msun"];scaled["star"]["mass_msun"]*=factor
    for b in scaled["bodies"]:b["mass_msun"]*=factor
    alt,why=decode_system(scaled,bounds)
    if why:raise ValueError(why)
    control=track(alt,"ias15",True,16384)
    r=truth["ias15"];agrees=(r["cause"]==truth["bs"]["cause"] and r["pairs"]==truth["bs"]["pairs"])
    def labels(tr):
        # Trackers give 1-based REBOUND particle indices for named pairs, with 0 denoting the star.
        return [[("star" if i==0 else base["ids"][i-1]) for i in pair] for pair in tr["pairs"]]
    return dict(opening_sha256=digest,named_count=base["named"],removed_statistical_populations=528,
        intervention="Exact registered named initial states, with the continuum and all non-Newtonian forces removed. This is an external diagnostic for the 34-body component only.",
        full_registered_model_recommendation="continue native-field fallback until the actual force inventory is validated",
        native_direct=truth,agreement_on_pair_and_type=agrees,named_pair=labels(r),step_timing_uncertainty_P=abs(truth["bs"]["t"]-r["t"]),
        same_q_one_solar_mass_control=dict(result=control,delta_P=abs(control["t"]-r["t"]),same_pair_and_type=(control["pairs"],control["cause"])==(r["pairs"],r["cause"])),
        paired_reference_seconds=seconds,public_prediction=out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("inventory",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();r=test(a.bundle,a.inventory);a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(r["native_direct"]["ias15"]["cause"],r["named_pair"],r["native_direct"]["ias15"]["t"],r["public_prediction"]["status"])
