"""Prepare short-clock projection inputs for independently pinned simulation suites."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from conjunction_clock import encounter_inputs


def one(row):
    rec=row["records"].get("active")
    if rec is None or rec["known_any"][0]!=0:return None
    y=[rec["known_any"][row["edges"].index(k)] for k in (4,16)]
    return row["seed"],row["layout"],encounter_inputs(row),[-1 if v is None else v for v in y]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    records=[json.loads(s) for s in a.source.read_text().splitlines()]
    roles={r["exam_role"] for r in records}
    if len(roles)!=1:raise ValueError("mixed exam roles")
    with ProcessPoolExecutor(a.workers) as pool:
        data=[r for r in pool.map(one,records,chunksize=8) if r is not None]
    seeds,layouts,x,y=zip(*data)
    np.savez_compressed(a.output,seeds=seeds,layouts=layouts,x=x,y=y,role=roles.pop(),
                        source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest())
