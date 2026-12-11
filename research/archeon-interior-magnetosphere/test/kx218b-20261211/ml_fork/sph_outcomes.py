"""First-contact iron–silicate outcomes from the Emsenhuber et al. (2024) SPH table.

Only the measured/conditionally supported channels can supervise training.
The remaining debris mass is a reservoir; the published aggregate table does
not identify the masses or trajectories of its individual fragments.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

DOI="10.3847/PSJ/ad2178"
TABLE_SHA="9e058accb36180b1157cc5c490c8477d8bc069c65e87f769d4f8a6c799ce0511"
SCHEMA="kx218b-first-contact-sph-v0.3.0"
CHANNELS=("largest_core_fraction","runner_core_fraction","runner_scaled_energy","runner_impact_parameter",
          "runner_peri_cos","runner_peri_sin","debris_rms_over_vesc")


def inputs(target_earth,gamma,target_core,impactor_core,speed_ratio,angle_deg):
    if min(target_earth,gamma,speed_ratio)<=0 or not 0<=angle_deg<=90:
        raise ValueError("invalid physical contact")
    return [math.log10(target_earth),math.log(gamma),target_core,impactor_core,
            math.log(speed_ratio),math.sin(math.radians(angle_deg))]


def read_table(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=TABLE_SHA:
        raise ValueError("unexpected SPH source")
    rows=[]
    for s in path.read_text().splitlines():
        if not s.startswith(("lhs_1000","lhs_250")): continue
        def optional(i,j):
            text=s[i:j].strip()
            return float(text) if text else None
        mass,gamma,z1,z2,vel,angle=[float(s[i:j]) for i,j in
            [(13,24),(25,33),(34,42),(43,51),(52,60),(61,67)]]
        lr,sr,debris=[float(s[i:j]) for i,j in [(192,202),(203,212),(213,222)]]
        fractions=np.array([1+lr*gamma,(1+sr)*gamma,debris*gamma])/(1+gamma)
        if fractions.min()<0 or abs(fractions.sum()-1)>1e-5: continue
        # Largest/second are clumps ordered by mass. Renormalize printed rounding only.
        fractions/=fractions.sum()
        if fractions[1]>fractions[0]+1e-5:
            raise ValueError("unexpected remnant ordering")
        peri=optional(282,291)
        y=[optional(233,241),optional(302,310),optional(262,272),optional(273,281),
           math.cos(peri) if peri is not None else None,math.sin(peri) if peri is not None else None,
           optional(337,345)]
        regime=int(s[68])
        rows.append(dict(key=(s[:8].strip(),int(s[9:12])),x=inputs(mass,gamma,z1,z2,vel,angle),
            fractions=fractions.tolist(),aux=y,regime=regime))
    if len({r["key"] for r in rows})!=len(rows) or len(rows)!=1210:
        raise ValueError("unexpected first-contact sample set")
    return rows


class MaterialNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(6))
        self.register_buffer("scale",torch.ones(6))
        self.register_buffer("aux_mean",torch.zeros(len(CHANNELS)))
        self.register_buffer("aux_scale",torch.ones(len(CHANNELS)))
        self.layers=nn.Sequential(nn.Linear(6,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                  nn.Linear(64,64),nn.SiLU())
        self.masses=nn.Linear(64,3)
        self.positive=nn.Linear(64,1)
        self.properties=nn.Linear(64,len(CHANNELS))

    def forward(self,x):
        h=self.layers((x-self.mean)/self.scale)
        # Predict how much remains outside the debris, then the smaller clump's
        # share of this bound mass. A distinct head carries the atom at zero.
        raw=self.masses(h)
        debris=torch.sigmoid(raw[:,0])
        pair=raw[:,1:].softmax(1)
        runner=(1-debris)*torch.minimum(pair[:,0],pair[:,1])
        frac=torch.stack((1-debris-runner,runner,debris),1)
        return frac,self.positive(h).squeeze(1),self.properties(h)


def settle_fractions(total,fractions,line,resolved=None):
    """Partition material at one instant. Supplied fragment masses are in Earth masses."""
    f=np.asarray(fractions,dtype=float)
    if (f.shape!=(3,) or not np.isfinite(f).all() or f.min()<0 or not np.isfinite([total,line]).all()
            or min(total,line)<=0 or abs(f.sum()-1)>1e-6):
        raise ValueError("invalid material inventory")
    largest,second,_=(total*f/f.sum()).tolist()
    debris=max(0.,total-largest-second)
    bodies=[]; field=0.
    for name,m in (("largest",largest),("runner",second)):
        if m>=line: bodies.append(dict(kind=name,mass=m))
        else: field+=m
    fragments=() if resolved is None else resolved
    if any(not np.isfinite(m) or m<=0 for m in fragments):
        raise ValueError("invalid resolved fragment mass")
    paid=math.fsum(fragments)
    if paid>debris+1e-12*total: raise ValueError("fragment list exceeds the SPH debris budget")
    for m in fragments:
        if m>=line: bodies.append(dict(kind="resolved_fragment",mass=m))
        else: field+=m
    remainder=max(0.,debris-paid)
    # Even a complete measured list needs its resolution limit. If the residual
    # can still fund a resolved body, report it pending a measured size spectrum.
    pending=remainder if remainder>=line else 0.
    field+=remainder-pending
    residual=math.fsum([field,pending,*[b["mass"] for b in bodies]])-total
    if abs(residual)>2e-12*total: raise ArithmeticError("material ownership does not close")
    return dict(bodies=bodies,field_mass=field,unresolved_size_distribution_mass=pending,
                material_residual=residual)
