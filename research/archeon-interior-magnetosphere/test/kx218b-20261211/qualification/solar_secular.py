"""Stream a convergence ensemble of modern planetary orbital vectors at fixed intervals."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import rebound
from solar_replay import IDS, build, elements, states


def secular_vectors(sim):
    cart = states(sim, False)
    cart -= cart[0].copy()
    vectors = []
    for idx,row in zip(IDS[1:], cart[1:]):
        a, ecc, pole = elements(row, sim.G, sim.particles[str(idx)].m)
        vectors.append([a,*ecc,*pole])
    return vectors


def run(args):
    exam = json.loads(args.exam.read_text())
    config = dict(exam_sha256=hashlib.sha256(args.exam.read_bytes()).hexdigest(),
                  steps_per_year=args.steps, sample_years=args.sample, gr_potential=args.gr,
                  model="eight planetary system barycenters; WHFast Jacobi",
                  columns=["a_au","ecc_x","ecc_y","ecc_z","pole_x","pole_y","pole_z"],
                  reference_frame=exam["frame"], rebound=rebound.__version__)
    directory = args.output
    directory.mkdir(parents=True,exist_ok=True)
    saved = directory/"config.json"
    if saved.is_file() and json.loads(saved.read_text()) != config:
        raise ValueError("different integration configuration in output")
    saved.write_text(json.dumps(config,indent=2)+"\n")
    sim, _ = build(exam,"whfast")
    sim.dt = 365.25/args.steps
    sim.ri_whfast.corrector = 11
    sim.ri_whfast.safe_mode = 0
    index_path = directory/"checkpoint.json"
    year = 0
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        year = index["year"]
        sim = rebound.Simulation(str(directory/index["binary"]))
    extra = None
    if args.gr:
        import reboundx
        extra = reboundx.Extras(sim)
        force = extra.load_force("gr_potential")
        force.params["c"] = 299792.458*86400/exam["au_km"]
        extra.add_force(force)
    def energy():
        return sim.energy() + (extra.gr_potential_potential(force) if extra else 0.)
    if year:
        e0,l0 = index["energy_initial"],np.array(index["angular_momentum_initial"])
    else:
        e0 = energy()
        l0 = np.array(list(sim.angular_momentum()))
    if args.years % args.sample or args.block % args.sample:
        raise ValueError("sample spacing must divide all intervals")
    while year < args.years:
        block_size = min(args.block,50000) if year == 0 else args.block
        end = min(year+block_size,args.years)
        times = np.arange(year,end+args.sample,args.sample,dtype=int)
        vectors, drifts = [], []
        tic = time.monotonic()
        for t in times:
            if t != year:
                sim.steps(int(args.sample*args.steps))
            sim.synchronize()
            if abs(sim.t/365.25-t) > 1e-4:
                raise ArithmeticError("time grid drift")
            vectors.append(secular_vectors(sim))
            drifts.append([energy()/e0-1,np.linalg.norm(np.array(list(sim.angular_momentum()))-l0)/np.linalg.norm(l0)])
        root = f"through-{end:09d}"
        np.savez_compressed(directory/(root+".npz"),years=times,orbits=vectors,drifts=drifts)
        archive = directory/(root+".bin")
        sim.save_to_file(str(archive),delete_file=True)
        index = dict(year=int(end),binary=archive.name,energy_initial=e0,angular_momentum_initial=l0.tolist(),
                     block_seconds=time.monotonic()-tic,maximum_absolute_drifts=np.max(np.abs(drifts),axis=0).tolist())
        tmp = directory/"checkpoint.partial"
        tmp.write_text(json.dumps(index,indent=2)+"\n");tmp.replace(index_path)
        print(json.dumps(index),flush=True)
        year = end


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exam",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--steps",type=int,required=True);p.add_argument("--years",type=int,required=True)
    p.add_argument("--sample",type=int,default=100);p.add_argument("--block",type=int,default=50000)
    p.add_argument("--gr",action="store_true");run(p.parse_args())
