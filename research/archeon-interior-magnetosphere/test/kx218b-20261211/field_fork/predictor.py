"""Refresh a local instability forecast after material changes; keep external perturbers in TRACE."""
import hashlib
import json
import math
from pathlib import Path
import subprocess


def snapshot(system):
    sim = system.direct_sim
    star = sim.particles[0]
    def row(p, radius):
        return [p.m, radius, list(p.xyz), list(p.vxyz)]

    solids = []
    for p in list(sim.particles)[1:]:
        b = system.bodies.get(p.name)
        if b is None or "f216" in system.g.info[p.name]:
            continue  # packet, tracer node or material source
        orbit = p.orbit(primary=star)
        a = orbit.a
        ok = (b["kind"] != "giant" and 1e-7 <= p.m/star.m <= 1e-4
              and math.isfinite(a) and a > 0 and 0 <= orbit.e < 1)
        solids.append((a, p.name, ok, row(p, system.radii[p.name])))
    solids.sort(key=lambda s: (s[0], s[1]))
    # Build adjacency BEFORE masking. A missing intervening body breaks the trio.
    groups = [solids[i:i+3] for i in range(len(solids)-2)
              if all(s[2] for s in solids[i:i+3])]
    return dict(G=sim.G, star=row(star, star.r), trios=[[s[3] for s in g] for g in groups]), [
        [s[1] for s in g] for g in groups]


class Predictor:
    def __init__(self, launcher):
        self.proc = subprocess.Popen([str(launcher), "-IB", str(Path(__file__).with_name("spock_worker.py"))],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.identity = self.read()
        except BaseException:
            self.close()
            raise

    def read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("SPOCK worker exited before returning its result")
        return json.loads(line)

    def forecast(self, system, horizon):
        request, names = snapshot(system)
        key = [system.observer.seed, system.observer.origin["root"], system.age, system.elapsed, request]
        digest = hashlib.sha256(json.dumps(key, allow_nan=False).encode()).hexdigest()
        # Common posterior draws across field steps isolate changes in the physical inputs.
        # Use a separate state-dependent seed for collision-pair sampling.
        stream = f"{system.observer.origin['root']}:{system.observer.seed}".encode()
        request["seed"] = int(hashlib.sha256(stream).hexdigest()[:8], 16)
        request["pair_seed"] = int(digest[:8], 16)
        request["horizon"] = horizon
        times = []
        if names:
            self.proc.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self.proc.stdin.flush()
            times = self.read()
        if len(times) != len(names):
            raise ValueError("incomplete instability forecast")
        return dict(year=system.elapsed, input_sha256=digest, predictions=[
            dict(trio=n, lower_years=t[0], median_years=t[1],
                 pair=None if t[2] is None else [n[i] for i in t[2]]) for n, t in zip(names, times)])

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        self.proc.stdout.close()


def needs_refinement(forecast, horizon):
    return any(r["lower_years"] is not None and r["lower_years"] <= horizon
               for r in forecast["predictions"])
