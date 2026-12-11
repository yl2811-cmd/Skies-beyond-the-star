"""Run the larger 16P examination separately from the initial preregistered test."""
import argparse
import json
from pathlib import Path
import torch
from benchmark_gate import sha,siblings,verified_exam


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path)
    p.add_argument("output",type=Path);p.add_argument("--previous",type=Path);a=p.parse_args()
    torch.set_num_threads(1);rules,recipe=verified_exam()
    r=siblings(a.bundle,a.previous,rules,recipe,"replication_exam_only")
    r["weights_bundle"]=sha(a.bundle);a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(r.get("scores",{}));raise SystemExit(0 if r["passed"] else 2)
