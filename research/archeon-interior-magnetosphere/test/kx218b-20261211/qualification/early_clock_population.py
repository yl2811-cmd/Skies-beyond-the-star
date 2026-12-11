"""New short-window physical training families and independent confirmation with disjoint birth seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from solar_siblings import RECIPE,record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("--role",choices=("train","validation","candidate_confirmation"),required=True)
    p.add_argument("--workers",type=int,default=3);a=p.parse_args()
    config=RECIPE.parent/"early-clock-training.json";spec=json.loads(config.read_text());cfg=json.loads(RECIPE.read_text())
    parent=hashlib.sha256(RECIPE.read_bytes()).hexdigest();digest=hashlib.sha256(config.read_bytes()).hexdigest()
    rule=spec[a.role];jobs=[(cfg,parent,a.role,seed,v,16) for seed in range(rule["start"],rule["start"]+rule["count"])
                         for v in spec["variants"]]
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".partial")
    with tmp.open("x") as f,ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(record,jobs):
            row["early_clock_source_sha256"]=digest;f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()
    tmp.replace(a.output);print(len(jobs),digest)
