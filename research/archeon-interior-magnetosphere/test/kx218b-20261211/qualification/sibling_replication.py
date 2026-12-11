"""Accumulate a new, locked, 16P natural sibling cohort without changing the archived exam or fitting set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from solar_siblings import RECIPE,record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    specfile=RECIPE.parent/"sibling-replication.json";spec=json.loads(specfile.read_text());cfg=json.loads(RECIPE.read_text())
    parent=hashlib.sha256(RECIPE.read_bytes()).hexdigest()
    digest=hashlib.sha256(specfile.read_bytes()).hexdigest()
    jobs=[(cfg,parent,spec["role"],seed,v,spec["horizon_inner_periods"]) for seed in
          range(spec["start_seed"],spec["start_seed"]+spec["families"]) for v in spec["variants"]]
    if a.output.exists():raise FileExistsError(a.output)
    tmp=a.output.with_suffix(".partial")
    with tmp.open("x") as f,ProcessPoolExecutor(a.workers) as pool:
        for row in pool.map(record,jobs):
            row["replication_sha256"]=digest;f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()
    tmp.replace(a.output);print(len(jobs),digest)
