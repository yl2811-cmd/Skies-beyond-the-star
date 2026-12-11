"""Run one isolated KX218B field-coupled experiment with the registered KX218 interpreter."""
import argparse
import hashlib
import json
import fcntl
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from material import bind_observer
from passages import install_detector
from predictor import Predictor, needs_refinement

SUPPORT = Path.home() / "Library/Application Support/SKBS"
HYBRID = SUPPORT / "KX218-supply-tilt-20261204/hybrid"
TREE = HYBRID / "paper9-baseline11-20261210/research/archeon-interior-magnetosphere/test/kx218-shared-runtime-20261203i"
LAUNCHER = SUPPORT / "KX218B-spock-20261211/run.sh"
# Read only the switch values used by the registered C comparison.
C_SPEC = HYBRID / "qualification-c1-20261211/c/c-smoke-r09-n16-k0/growth-log.json"


def run(work, root, years, seed=0, control=False):
    sys.path.insert(0, str(TREE))
    import runtime
    import paper_switches as sw
    from contextlib import nullcontext
    from contextlib import closing
    spec = json.loads(C_SPEC.read_bytes())["spec"]
    for k, v in (spec["switches"] | spec["more"]).items():
        if not hasattr(sw, k):
            raise ValueError("unrecognized source switch " + k)
        setattr(sw, k, v)
    sw.check()
    work.mkdir(parents=True, exist_ok=True)
    # Native build caches are shared inside work. Hold one driver lock across writer creation as well.

    with (work / ".kx218b.lock").open("a") as lock, (closing(Predictor(LAUNCHER)) if not control else nullcontext(None)) as model:
        fcntl.flock(lock, fcntl.LOCK_EX)
        detectors = []
        original = runtime.System
        parent_writer = runtime.writer
        code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py") if not p.name.startswith("test")}
        runtime.writer = lambda: "kx218b-" + runtime.digest([parent_writer(), code,
            model.identity if model else "no forecast paired control"])
        def construct(*args, **kwargs):
            system = original(*args, **kwargs)
            bind_observer(system.observer)
            restore_detector = install_detector(system)
            detectors.append(restore_detector)
            advance = system.step
            def step(limit):
                horizon = min(limit-system.elapsed, system.cadence)
                forecast = model.forecast(system, horizon) if model else dict(year=system.elapsed, predictions=[])
                refine = needs_refinement(forecast, horizon)
                proposed = [r for r in forecast["predictions"] if r["pair"] is not None
                            and 0 < r["median_years"] <= horizon]
                system.emulator_event = None
                if proposed:
                    event = min(proposed, key=lambda r: r["median_years"])
                    due = system.elapsed + event["median_years"]
                    if due > system.elapsed:
                        system.emulator_event = (due, event["pair"], int(forecast["input_sha256"][:16],16))
                system.refine_orbit = refine
                # Native field transfer, e/i exchange, grinding, radiation, and physical
                # collisions share the same clock. Discard the forecast when this step returns.
                try:
                    advance(min(limit, system.elapsed+horizon))
                finally:
                    system.refine_orbit = False
                system.emulator_event = None
                forecast.update(end=system.elapsed, refined=refine)
                system.g._f216["rec"].append(dict(k="kx218b_forecast", **forecast))
                print(json.dumps({"start":forecast["year"], "end":system.elapsed,
                                  "rocky_trios":len(forecast["predictions"]), "refined":refine}), flush=True)
            system.step = step
            return system
        runtime.System = construct
        mode = runtime.registered_mode.set(True)
        try:
            return runtime.run(work, root, work / ("root-%02d" % root), years, 3.26,
                seed=seed, reach=0., zone=True, lod=dict(tol=.01, floor=0, max=8, jump_from=3),
                grid=dict(auto=[[1e-4,.10],[1e-3,.25]], span=1e6))
        finally:
            runtime.registered_mode.reset(mode)
            for restore in reversed(detectors):
                restore()
            runtime.System = original
            runtime.writer = parent_writer


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--root", type=int, default=9)
    p.add_argument("--years", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--control", action="store_true", help="same field and tides, without the SPOCK time forecast")
    a = p.parse_args()
    print(json.dumps(run(a.work.resolve(), a.root, a.years, a.seed, a.control), allow_nan=False))
