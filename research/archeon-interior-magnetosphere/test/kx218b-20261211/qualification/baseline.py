"""Re-score the released SPOCK weights and summarize the existing ten-planet run."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import unittest

import numpy as np
import rebound
from scipy.stats import rankdata
import spock
from spock import DeepRegressor
from spock.test import test_emulator
import torch


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ten_planet_run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    package = Path(spock.__file__).parent
    cases = package/"test"/"test100ResTest.csv"
    model = DeepRegressor()
    truth, scores = [], []
    with cases.open() as f:
        data = list(csv.DictReader(f))
    tic = time.perf_counter()
    for start in range(0, len(data), 8):
        sims = []
        for row in data[start:start+8]:
            sim = rebound.Simulation()
            sim.G = 4*np.pi**2
            for i in range(4):
                sim.add(**{k:float(row[f"p{i}{k}"]) for k in ("m","x","y","z","vx","vy","vz")})
            sims.append(sim)
            truth.append(row["Stable"].lower() in ("true","1","1.0"))
        scores.extend(model.predict_stable(sims, seed=218+start, samples=1000, max_model_samples=30))
    scores = np.asarray(scores)
    positive = np.asarray(truth)
    n = positive.sum()
    auc = (rankdata(scores)[positive].sum()-n*(n+1)/2)/(n*(len(data)-n))
    sec = time.perf_counter()-tic
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_emulator)
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log).run(suite)
    batch = json.loads(args.ten_planet_run.read_text())
    assert len(batch) == len({r["seed"] for r in batch}) == 100
    assert all(r["case"] == "lammers" for r in batch)
    files = [p for p in (package/"models").rglob("*") if
             p.is_file() and (p.suffix in (".torch",".safetensors") or p.parent.name=="regression")]
    report = dict(spock=spock.__version__, rebound=rebound.__version__, torch=str(torch.__version__),
                  inputs={str(p.relative_to(package)):digest(p) for p in [cases,*sorted(files)]},
                  original_instability=dict(n=len(data),stable=int(n),auc=float(auc),threshold=.93,
                      seconds=sec, predicted_stable=scores.tolist()),
                  upstream_tests=dict(tests=result.testsRun,passed=result.wasSuccessful(),log=log.getvalue()),
                  ten_planets=dict(source_sha256=digest(args.ten_planet_run),
                      seeds=[min(r["seed"] for r in batch),max(r["seed"] for r in batch)],
                      summary="prior local emu_run.py, installed original giant impact emulator",
                      rows=[{k:r[k] for k in ("seed","N","dLz","dE","t","wall_s")} for r in batch],
                      median_abs_dLz=float(np.median([abs(r["dLz"]) for r in batch])),
                      median_abs_dE=float(np.median([abs(r["dE"]) for r in batch]))))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if not result.wasSuccessful() or not auc > .93:
        raise SystemExit("Upstream baseline failed; inspect receipt")
    print(f"{len(data)} published cases, ROC AUC {auc:.4f}; {result.testsRun} upstream tests passed")


if __name__ == "__main__":
    main()
