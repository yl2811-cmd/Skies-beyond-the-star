"""Short-window transfer experiment for first Hill entry in undamped Newtonian trios."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import rebound
import torch
from checkpoint_archive import archive
from spock import CollisionMergerClassifier
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"qualification"))
from orbit_pilot import HORIZON, PAIRS, new_sim


EDGES = [4., 8., float(HORIZON)]
SCHEMA = "kx218b-first-hill-1P-16P-v1"


def features(mass, cart, radii, period):
    """Only read the first orbit. Caller supplies dimensionless barycentric inputs."""
    sim = new_sim(mass, cart)
    sim.rotate(rebound.Rotation.to_new_axes(newz=sim.angular_momentum()))
    ps = sim.particles
    samples = []
    for t in np.linspace(0, period, 16):
        sim.integrate(t)
        orbits = [p.orbit(primary=ps[0]) for p in ps[1:]]
        a,e,i,w,node = np.array([[getattr(o,k) for o in orbits]
                                 for k in ("a","e","inc","pomega","Omega")])
        if np.any(a <= 0) or np.any(e >= 1):
            raise ValueError("unbound context outside the short-window experiment")
        samples.append(np.r_[a, np.log10(np.maximum(e,1e-15)), np.log10(np.maximum(i,1e-15)),
                             np.sin(w),np.cos(w),np.sin(node),np.cos(node)])
    context = []
    for j,k in PAIRS:
        hill = radii[j-1]+radii[k-1]
        dx = np.asarray(ps[j].xyz)-ps[k].xyz
        dv = np.asarray(ps[j].vxyz)-ps[k].vxyz
        context.extend((np.arcsinh((a[k-1]-a[j-1]-a[k-1]*e[k-1]-a[j-1]*e[j-1])/hill),
                        np.log(np.linalg.norm(dx)/hill), float(dx@dv)/(np.linalg.norm(dx)*np.linalg.norm(dv))))
    return np.r_[np.log10(mass[1:]/mass[0]), np.mean(samples,axis=0),
                 np.std(samples,axis=0,ddof=1),context].astype("float32")


class HillModel(nn.Module):
    def __init__(self, initialize=True):
        super().__init__()
        released = CollisionMergerClassifier().class_model
        self.encoder = released.input
        self.pair = released.predict
        if not initialize:
            self.encoder.reset_parameters()
            self.pair.reset_parameters()
        self.context = nn.Linear(9,30,bias=False)
        nn.init.zeros_(self.context.weight)
        self.clock = nn.Linear(30,len(EDGES))
        old_mean = np.r_[released.mass_means,released.orb_means,np.zeros(21)]
        old_scale = np.r_[released.mass_stds,released.orb_stds,released.orb_stds]
        self.register_buffer("mean",torch.tensor(np.r_[old_mean,np.zeros(9)],dtype=torch.float32))
        self.register_buffer("scale",torch.tensor(np.r_[old_scale,np.ones(9)],dtype=torch.float32))

    def forward(self,x):
        z = (x-self.mean)/self.scale
        h = torch.relu(self.encoder(z[:,:45])+self.context(z[:,45:]))
        return self.clock(h), self.pair(h)


def examples(path):
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("repeated trajectory family")
    if any(r.get("horizon_periods", HORIZON)!=HORIZON for r in rows):
        raise ValueError("the short-window estimator requires the 16-orbit study design")
    valid = [r for r in rows if r["mask"]["first_hill"] and r["observed_periods"]>1]
    x = np.stack([features(np.asarray(r["mass"]),r["cartesian"],r["birth_hill"],r["inner_period"])
                  for r in valid])
    pair = np.array([PAIRS.tolist().index(r["pair"]) if r["pair"] else -1 for r in valid])
    interval = np.array([np.searchsorted(EDGES,r["observed_periods"],side="left") if r["pair"]
                         else len(EDGES) for r in valid])
    if not np.isfinite(x).all() or np.any(interval[pair>=0]>=len(EDGES)):
        raise ValueError("invalid time or input")
    return valid,torch.from_numpy(x),torch.tensor(interval),torch.tensor(pair)


def objective(output, interval, pair):
    clock, logits = output
    idx = torch.arange(len(EDGES),device=clock.device)
    exposed = idx <= interval[:,None]
    event = idx == interval[:,None]
    nll = F.binary_cross_entropy_with_logits(clock,event.float(),reduction="none")
    value = (nll*exposed).sum(dim=1).mean()
    observed = pair>=0
    if observed.any():
        value = value + F.cross_entropy(logits[observed],pair[observed],reduction="sum")/len(pair)
    return value


def fit(mode, x, interval, pair, train, val, device):
    torch.manual_seed(218)
    model = HillModel(initialize=mode!="scratch").to(device)
    x,interval,pair = [v.to(device) for v in (x,interval,pair)]
    train,val = train.to(device),val.to(device)
    model.mean[45:] = x[train,45:].mean(0)
    model.scale[45:] = x[train,45:].std(0).clamp_min(.05)
    for layer in (model.encoder,model.pair):
        layer.requires_grad_(mode=="scratch")
    initial = model.encoder.weight.detach().cpu().clone()
    opt = torch.optim.AdamW([{"params":[*model.encoder.parameters(),*model.pair.parameters()],"lr":.0005},
                             {"params":[*model.clock.parameters(),*model.context.parameters()],"lr":.003}])
    rng = torch.Generator().manual_seed(218)
    best = None
    val_loss = float("inf")
    for epoch in range(60):
        if mode=="transfer" and epoch==8:
            model.encoder.requires_grad_(True)
            model.pair.requires_grad_(True)
        order = train[torch.randperm(len(train),generator=rng).to(device)]
        for ids in order.split(96):
            value = objective(model(x[ids]),interval[ids],pair[ids])
            if not torch.isfinite(value):
                raise ValueError("non-finite loss")
            opt.zero_grad()
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
        with torch.no_grad():
            v = float(objective(model(x[val]),interval[val],pair[val]).cpu())
        if v < val_loss:
            val_loss = v
            best = dict(epoch=epoch+1,model={k:t.detach().cpu().clone() for k,t in model.state_dict().items()},
                        optimizer=copy.deepcopy(opt.state_dict()),shuffle_rng=rng.get_state())
    model.cpu().load_state_dict(best["model"])
    best["encoder_shift"] = float(torch.linalg.vector_norm(model.encoder.weight.detach()-initial))
    best["val_loss"] = val_loss
    return model.eval(),best


@torch.no_grad()
def evaluate(model,x,interval,pair,indices):
    clock, logits = model(x[indices])
    prob = 1-torch.prod(torch.sigmoid(-clock),dim=1)
    target = pair[indices]>=0
    return dict(n=len(indices),events=int(target.sum()),empirical=float(target.float().mean()),
                predicted=float(prob.mean()),brier=float((prob-target.float()).square().mean()),
                joint_nll=float(objective((clock,logits),interval[indices],pair[indices])),
                pair_accuracy=float((logits[target].argmax(1)==pair[indices][target]).float().mean())
                              if target.any() else None)


def train(args):
    start = time.perf_counter()
    rows,x,interval,pair = examples(args.data)
    split = np.asarray([r["split"] for r in rows])
    train_ids,val_ids,test_ids = [torch.from_numpy(np.flatnonzero(split==k)) for k in ("train","validation","test")]
    families = np.asarray([r["family"] for r in rows])
    report = dict(schema=SCHEMA,device=args.device,torch=str(torch.__version__),data_sha256=hashlib.sha256(
                  args.data.read_bytes()).hexdigest(),splits={k:int((split==k).sum()) for k in np.unique(split)},
                  horizon_periods=EDGES,context_periods=1,metrics={})
    ytest = (pair[test_ids]>=0).float()
    train_rate = (pair[train_ids]>=0).float().mean()
    report["constant_brier"] = float((ytest-train_rate).square().mean())
    heldout = {rows[i]["id"]:dict(family=rows[i]["family"],pair=rows[i]["pair"],
               observed_periods=rows[i]["observed_periods"]) for i in test_ids.tolist()}
    brier_rows = {}
    for mode in ("frozen","scratch","transfer"):
        model,best = fit(mode,x,interval,pair,train_ids,val_ids,args.device)
        groups = {f:torch.from_numpy(np.flatnonzero((split=="test")&(families==f))) for f in sorted(set(families))}
        report["metrics"][mode] = dict(held_out=evaluate(model,x,interval,pair,test_ids),
            by_family={f:evaluate(model,x,interval,pair,ids) for f,ids in groups.items()},
            val_loss=best["val_loss"],best_epoch=best["epoch"],encoder_shift=best["encoder_shift"])
        with torch.no_grad():
            clock,types = model(x[test_ids])
            probs = 1-torch.cumprod(torch.sigmoid(-clock),dim=1)
            brier_rows[mode] = (probs[:,-1]-ytest).square().numpy()
            for j,i in enumerate(test_ids.tolist()):
                heldout[rows[i]["id"]][mode] = dict(cumulative=probs[j].tolist(),
                                        pair_probabilities=torch.softmax(types[j],dim=0).tolist())
        if mode=="transfer":
            path = args.output/"hill.pt"
            tmp = path.with_suffix(".pending")
            torch.save(dict(schema=SCHEMA,model=best["model"],optimizer=best["optimizer"],
                            shuffle_rng=best["shuffle_rng"],epoch=best["epoch"],
                            data_sha256=report["data_sha256"]),tmp)
            archive(tmp)
            tmp.replace(path)
            report["weights_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if args.device == "mps":
                with torch.no_grad():
                    gpu = model.to("mps")(x[test_ids].to("mps"))
                    gpu_loss = objective(gpu,interval[test_ids].to("mps"),pair[test_ids].to("mps"))
                    report["cpu_mps_max_logit_delta"] = max(float((a-b.cpu()).abs().max())
                                                          for a,b in zip((clock,types),gpu))
                    report["cpu_mps_loss_delta"] = abs(float(gpu_loss.cpu())-
                        report["metrics"][mode]["held_out"]["joint_nll"])
    # Paired by system, preserving the number of held-out roots in each architecture.
    rng = np.random.default_rng(218)
    groups = [np.flatnonzero(families[test_ids.numpy()]==f) for f in sorted(set(families))]
    draws = np.concatenate([rng.choice(g,(2000,len(g)),replace=True) for g in groups],axis=1)
    report["paired_brier_difference_95pct"] = {k:np.quantile(
        (brier_rows["transfer"]-brier_rows[k])[draws].mean(1),[.025,.975]).tolist() for k in ("frozen","scratch")}
    (args.output/"hill-holdout.json").write_text(json.dumps(heldout,allow_nan=False)+"\n")
    report["seconds_including_features"] = time.perf_counter()-start
    (args.output/"hill-training.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["metrics"]["transfer"]["held_out"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",choices=("cpu","mps"),default="cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    train(args)
