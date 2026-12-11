"""Batch trained SPOCK calls across real solid trios. No N-body integration in inference."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from features import features, PAIRS
from network import load


def predict(model,req):
    bodies=req["bodies"]; n=len(bodies)
    if n<3:return []
    trios=[bodies[i:i+3] for i in range(n-2)]
    values=[features(g,req["star"],req["G"],[b.get("tau_e_years") or np.inf for b in g]) for g in trios]
    with torch.inference_mode():
        x=torch.tensor(np.stack([v[0] for v in values]))
        probs,mu,sigma,geometry=model(x)
        probs=probs.softmax(1).numpy(); mu=mu.numpy(); sigma=sigma.numpy(); geometry=geometry.numpy()
    out=[]
    for t,p,a,s,g,(_,P) in zip(trios,probs,mu,sigma,geometry,values):
        names=[b["name"] for b in t]
        # One joint draw for each conditional event. Discard after the next field update.
        key=json.dumps([req["seed"],req["year"],names],separators=(",",":")).encode()
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],"big"))
        wait=P*10.**np.clip(a+s*rng.normal(),-12,20)
        j,k=PAIRS[rng.choice(3,p=p/p.sum())]
        out.append(dict(trio=names, pair=[names[j],names[k]], delay_years=float(wait),
            median_years=float(P*10.**np.clip(a,-12,20)),lower_years=float(P*10.**np.clip(a-s,-12,20)),
            roche_probability=float(torch.sigmoid(torch.tensor(g[0]))),
            peri_over_surface=float(10.**np.clip(g[1],-6,3)),vinf_over_vk=float(10.**np.clip(g[2],-6,2))))
    return out


if __name__=="__main__":
    p=Path(sys.argv[1]); model=load(p);torch.set_num_threads(1)
    print(json.dumps(dict(weights_sha256=hashlib.sha256(p.read_bytes()).hexdigest())),flush=True)
    for line in sys.stdin:
        print(json.dumps(predict(model,json.loads(line)),allow_nan=False),flush=True)
