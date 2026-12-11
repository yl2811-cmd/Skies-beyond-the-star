"""Mac transfer training with censored event times, conditional pair, and encounter geometry losses."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from network import ArcheonSPOCK


def read(files):
    keys=("seed","x","time","pair","kind","regime","encounter","qmin","qmax","peri","vinf","escape")
    arrays={k:[] for k in keys}; arrays["horizon"]=[]
    for f in files:
        with np.load(f,allow_pickle=False) as data:
            for k in keys:arrays[k].append(data[k])
            arrays["horizon"].append(np.full(len(data["seed"]),float(data["horizon"])))
    result={k:np.concatenate(v) for k,v in arrays.items()}
    if len(np.unique(result["seed"])) != len(result["seed"]):raise ValueError("duplicate system seeds")
    return result


def tensors(d,device):
    return [torch.as_tensor(a,device=device) for a in (d["x"],np.log10(d["time"]).astype("float32"),
        d["pair"].astype("int64"),d["kind"].astype("int64"),np.log10(np.maximum(d["peri"],1e-5)).astype("float32"),
        np.log10(np.maximum(d["vinf"],1e-5)).astype("float32"))]


def loss(out,y, pair, kind, peri, speed):
    logits,mu,scale,geo=out
    event=kind!=0
    z=(y-mu)/scale
    # log survival of a normal in log-time. Stable float32 on both MPS and CPU.
    surv=torch.special.log_ndtr(-z)
    time_loss=torch.where(event,.5*z.square()+scale.log()+.5*math.log(2*math.pi),-surv).mean()
    if not event.any():return time_loss
    return (time_loss+F.cross_entropy(logits[event],pair[event])+
            .35*F.binary_cross_entropy_with_logits(geo[event,0],(kind[event]==2).float())+
            .5*F.smooth_l1_loss(geo[event,1],peri[event])+.25*F.smooth_l1_loss(geo[event,2],speed[event]))


@torch.no_grad()
def scores(model,d):
    x,y,pair,kind,q,v=tensors(d,"cpu")
    out=model(x); logits,mu,sigma,geo=out
    ev=(kind>0).numpy(); pred=logits.argmax(1).numpy(); truth=pair.numpy()
    # Horizon Brier only where survival to the horizon or an actual event was observed.
    observed=~d["escape"] | ev
    prob=torch.special.ndtr((torch.tensor(np.log10(d["horizon"]),dtype=x.dtype)-mu)/sigma).numpy()
    def group(mask):
        yes=mask&ev
        return dict(systems=int(mask.sum()), events=int(yes.sum()), roche=int(((kind.numpy()==2)&mask).sum()),
                    pair_accuracy=float((pred[yes]==truth[yes]).mean()) if yes.any() else None,
                    horizon_brier=float(np.mean((prob[mask&observed]-ev[mask&observed])**2)),
                    observed_fraction=float(ev[mask&observed].mean()), mean_predicted=float(prob[mask&observed].mean()))
    return dict(loss=float(loss(out,y,pair,kind,q,v)),all=group(np.ones(len(x),bool)),
                by_regime={c:group(d["regime"]==c) for c in np.unique(d["regime"])},
                encounter_enriched=group(d["encounter"]),ordinary=group(~d["encounter"]),
                event_median_abs_log10_time=float(np.median(abs(mu.numpy()[ev]-y.numpy()[ev]))))


def main():
    p=argparse.ArgumentParser();p.add_argument("--train",nargs="+",type=Path,required=True)
    p.add_argument("--test",nargs="+",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["auto","cpu","mps"],default="auto");p.add_argument("--epochs",type=int,default=65)
    a=p.parse_args(); train=read(a.train);test=read(a.test)
    if set(train["seed"])&set(test["seed"]):raise ValueError("holdout overlaps training")
    val=(train["seed"]%17==5)
    validation={k:v[val] for k,v in train.items()};train={k:v[~val] for k,v in train.items()}
    torch.manual_seed(218);rng=np.random.default_rng(218);torch.set_num_threads(2)
    dev=("mps" if torch.backends.mps.is_available() else "cpu") if a.device=="auto" else a.device
    model=ArcheonSPOCK()
    initial={k:v.detach().clone() for k,v in model.named_parameters()}
    model.extra_mean.copy_(torch.tensor(train["x"][:,45:].mean(0)))
    model.extra_scale.copy_(torch.tensor(np.maximum(.05,train["x"][:,45:].std(0))))
    base=scores(model,test)
    model=model.to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.002)
    ts=tensors(train,dev);best=float("inf");best_weights=None;start=time.monotonic()
    for epoch in range(a.epochs):
        for ids in np.array_split(rng.permutation(len(train["x"])),math.ceil(len(train["x"])/192)):
            batch=[v[ids] for v in ts]; cost=loss(model(batch[0]),*batch[1:])
            if not torch.isfinite(cost):raise ValueError("nonfinite training objective")
            opt.zero_grad();cost.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
        with torch.no_grad():
            vs=tensors(validation,dev); vl=float(loss(model(vs[0]),*vs[1:]).cpu())
        if vl<best:
            best=vl;best_epoch=epoch+1
            best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model=model.cpu(); model.load_state_dict(best_weights)
    delta={k:float(torch.linalg.vector_norm(v.detach()-initial[k])) for k,v in model.named_parameters()
           if k.startswith(("input.","predict."))}
    assert all(v>0 for v in delta.values())
    stats=dict(schema="kx218b-spock-transfer-1",torch=str(torch.__version__),device=dev,seconds=time.monotonic()-start,
        train=len(train["seed"]),validation=len(validation["seed"]),test=len(test["seed"]),best_epoch=best_epoch,
        q_min=float(train["qmin"].min()),q_max=float(train["qmax"].max()),orbits=float(train["horizon"].max()),
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*a.train,*a.test]},
        released_parameter_delta_L2=delta,before=base,after=scores(model,test))
    a.output.mkdir(parents=True,exist_ok=True)
    tmp=a.output/"weights.pending";torch.save(dict(schema=stats["schema"],model=model.state_dict()),tmp)
    tmp.replace(a.output/"weights.pt")
    stats["weights_sha256"]=hashlib.sha256((a.output/"weights.pt").read_bytes()).hexdigest()
    (a.output/"training.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print(json.dumps(stats,allow_nan=False))

if __name__=="__main__":main()
