"""REBOUND 4/SPOCK process. Only inertial snapshots cross the REBOUND 5 ABI boundary."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import rebound
import spock
import torch
from spock import CollisionMergerClassifier, DeepRegressor

torch.set_num_threads(1)


def main():
    model = DeepRegressor()
    classifier = CollisionMergerClassifier()
    root = Path(spock.__file__).parent
    identity = hashlib.sha256()
    for f in sorted([*root.glob("*.py"), root / "models/collision_merger_classifier.torch", *(root / "models/regression").glob("*")]):
        if f.is_file():
            identity.update(f.name.encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    print(json.dumps({"model": identity.hexdigest(), "version": spock.__version__,
                      "rebound": rebound.__version__}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        sims = []
        for trio in request["trios"]:
            sim = rebound.Simulation()
            sim.G = request["G"]
            for m, r, x, v in [request["star"], *trio]:
                sim.add(m=m, r=r, x=x[0], y=x[1], z=x[2], vx=v[0], vy=v[1], vz=v[2])
            sim.move_to_com()
            sims.append(sim)
        # Fresh t=0 makes these remaining lifetimes in years at every field boundary.
        med, _, _, draws = model.predict_instability_time(
            sims, samples=100, max_model_samples=10, Ncpus=1,
            seed=request["seed"], return_samples=True)
        times = []
        for sim, center, sample in zip(sims, med, draws):
            low = np.sort(sample)[int(0.16 * len(sample))]
            if np.isnan(sample).any() or np.any(sample < 0):
                raise ValueError("invalid SPOCK posterior")
            pair = None
            if 0 < center <= request["horizon"]:
                classifier.seed = request["seed"]
                probs = np.asarray(classifier.predict_collision_probs(sim), float)
                # The short SPOCK trajectory can indicate ejection (all probabilities zero).
                if np.isfinite(probs).all() and np.all(probs >= 0) and probs.sum() > 0:
                    choice = np.random.default_rng(request["pair_seed"]+len(times)).choice(3, p=probs/probs.sum())
                    pair = [(0,1), (1,2), (0,2)][choice]
            times.append([float(t) if math.isfinite(t) else None for t in (low, center)] + [pair])
        print(json.dumps(times, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
