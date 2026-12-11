"""Independent DOP853 controls for native interval labels, including distant perturbers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from long_labels import experiment
from orbit_pilot import FAMILIES,PAIRS,TOL,at_time,distances,dop_reference,relative_error


def compare(item):
    row=item
    _,mass,cart,radii,period=experiment(row["family"],row["index"])
    if cart.tolist()!=row["cartesian"]: raise ValueError("audit does not reproduce the birth state")
    event,t,final=dop_reference(mass,cart,radii,period,row["horizon"],"tight")
    native,drift=at_time(mass,cart,t,1e-13)
    err=relative_error(final,native)
    j,k=PAIRS.T
    gap=distances(native)/(radii[j-1]+radii[k-1])-1
    at_surface=float(min(abs(gap))) if event=="hill_entry" else None
    certified=(event!="inside_at_birth" and err<=TOL["state"] and drift<=TOL["invariant"]
               and (at_surface is None or at_surface<=TOL["surface"]))
    strict=[int(event=="hill_entry" and t/period<=h) for h in row["edges"]]
    return dict(id=row["id"],family=row["family"],strict_certified=bool(certified),
                strict_event=event,strict_time=t/period,state_error=err,surface_error=at_surface,
                conservation=drift,binned_agreement=[None if pred is None or not certified else bool(pred==ref)
                    for pred,ref in zip(row["known_entry"],strict,strict=True)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--indices",type=int,nargs="+",default=[2600,2601]);p.add_argument("--workers",type=int,default=3)
    a=p.parse_args();rows=[json.loads(s) for s in a.native.read_text().splitlines()]
    selected=[r for r in rows if r["index"] in a.indices]
    if not selected or a.output.exists(): raise ValueError("no matched input or output already exists")
    tmp=a.output.with_suffix(".partial")
    with tmp.open("x") as f,ProcessPoolExecutor(a.workers) as pool:
        for result in pool.map(compare,selected):
            f.write(json.dumps(result,allow_nan=False)+"\n");f.flush()
    tmp.replace(a.output)
