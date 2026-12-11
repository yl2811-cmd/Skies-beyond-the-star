"""Transfer the SPOCK whole-system feature encoder and risk heads to compact 32-embryo, two-giant systems."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from train_system_clock import read,batch_loss
from system_clock import EDGES,pack,SCHEMA
from system_forecast import load_system_model


def probs(model,rows,dev):
    out=[]
    with torch.no_grad():
        for first in range(0,len(rows),20):out.extend(-torch.expm1(model(*pack(rows[first:first+20],dev))[0]).cpu().numpy())
    return np.array(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);p.add_argument("parent",type=Path);p.add_argument("out",type=Path);p.add_argument("--device",choices=("cpu","mps"),default="cpu");a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(21834);rg=np.random.default_rng(21834)
    spec=json.loads((Path(__file__).resolve().parents[1]/"qualification/benchmark_v2/compact-whole-system.json").read_text())
    db=[]
    for k in ("train","validation","test"):
        z,receipts=read([a.folder/(k+".npz")]);first=spec[k]["first_seed"]
        if any(not first<=r["seed"]<first+spec[k]["count"] for r in z) or receipts[0]["parent_sha256"]!=hashlib.sha256(a.parent.read_bytes()).hexdigest():raise ValueError("incorrect compact cohort")
        db.append(z)
    tr,va,te=db;net,ck=load_system_model(a.parent);net=net.to(a.device)
    comparison=probs(net,te,a.device);net.encoder[:4].requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=net.system.parameters()),dict(params=net.pairs.parameters()),dict(params=net.trios.parameters()),
        dict(params=net.hazard.parameters()),dict(params=net.pair_relative.parameters()),dict(params=net.pair_context.parameters()),
        dict(params=net.encoder[4:].parameters(),lr=.00005)],lr=.0006,weight_decay=.01);best=None
    for epoch in range(90):
        for batch in np.array_split(rg.permutation(len(tr)),max(1,len(tr)//18)):
            l=batch_loss(net,[tr[i] for i in batch],a.device);opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
        with torch.no_grad():v=float(np.mean([float(batch_loss(net,va[j:j+18],a.device).cpu()) for j in range(0,len(va),18)]))
        if best is None or v<best[0]:best=v,epoch,{k:t.detach().cpu().clone() for k,t in net.state_dict().items()}
        if epoch-best[1]>14:break
    net.load_state_dict(best[2]);pred=probs(net,te,a.device);scores={};acceptable=[];g=spec["gate"]
    for j,edge in enumerate(EDGES):
        if edge not in spec["epochs_P"]:continue
        y=np.array([r["labels"][j] for r in te]);known=y>=0
        yy=y[known];pp=pred[known,j];prior=comparison[known,j];train=np.array([r["labels"][j] for r in tr]);base=train[train>=0].mean()
        draw=rg.integers(len(yy),size=(5000,len(yy)));tail=.05/(2*4*3)
        def interval(vals):return np.quantile(vals[draw].mean(1),[tail,1-tail]).tolist()
        cost=(pp-yy)**2;bias=interval(pp-yy);delta=interval(cost-(base-yy)**2);old=interval(cost-(prior-yy)**2);issues=[]
        if max(abs(v) for v in bias)>g["max_abs_bias"]:issues.append("bias uncertainty")
        if delta[1]>g["max_brier_regression"]:issues.append("constant-baseline comparison")
        if min(yy.sum(),len(yy)-yy.sum())<g["min_positive_families"]:issues.append("too few positive or negative births")
        if len(te)<g["min_after_context"] or known.mean()<g["min_known_fraction"]:issues.append("incomplete reference")
        if not issues:acceptable.append(edge)
        scores[str(edge)]=dict(issues=issues,n=len(yy),events=int(yy.sum()),predicted=float(pp.mean()),observed=float(yy.mean()),
            brier=float(cost.mean()),bias_ci=bias,versus_constant_brier_ci=delta,versus_parent_extrapolation_ci=old)
    systems=np.stack([r["system"] for r in tr]);out=a.out;out.mkdir(exist_ok=True,parents=True)
    # Preserve the previous wide/sibling release in its own component. New weights carry the
    # true analytical birth support separately from finite Monte Carlo feature extrema.
    lo=systems.min(0);hi=systems.max(0)
    state=dict(schema=SCHEMA,model=best[2],compact_design=spec,qualified_edges=acceptable,
        domain_min=torch.tensor(lo),domain_max=torch.tensor(hi),named_q_bounds=[spec["rock_q"],[spec["outer_giant_q"][0],spec["inner_giant_q"][1]]],
        rock_to_giant_ratio_bounds=spec["rock_to_giant_axis_ratio"],parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest())
    path=out/"compact-system.pt";torch.save(state,path)
    report=dict(model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parent_sha256=state["parent_sha256"],device=a.device,
        independent_roles=[len(z) for z in db],qualified_edges=acceptable,scores=scores,epoch=best[1]+1,
        scope="no field or extra forces; inclination and mass ranges are physical support conditions. Parent extrapolation shown only as diagnostic.")
    (out/"compact-system-test.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");print(acceptable,scores)
