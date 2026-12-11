"""Post-encounter mass reservoirs and conditional rotation periods of differentiated iron/granite bodies."""
import csv
import hashlib
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sph_outcomes import MaterialNet


SCHEMA="kx218b-timpe-rotating-impact-v1"
COMMIT="4d50603faa2f560d89a949f75fdc91cce0970129"
TABLES={"12D_LHS10K.csv":"231bf3db085310da58a161dccf05b45df489d72dc7ea52a7649c892d0509785b",
        "12D_LHS500.csv":"490637455ea07239aa6284c8081fc65c7e5c92b1a8c052913984dbd4670369cb",
        "12D_LHS200.csv":"750c5bb90b388d847d08364ec3afac9dc2806222b7c57f297585dd8cbdfdae7e"}
PARTICLE_FLOOR=1000
FE_TOLERANCE=.01


def features(mass,gamma,b_inf,v_inf,cores,omega,theta,phi):
    if not 0<mass or not 0<gamma<=1 or not 0<=b_inf or not 0<v_inf:
        raise ValueError("invalid unbound encounter")
    if any(not 0<=z<=1 for z in cores) or any(w<0 for w in omega) or any(not 0<=t<=180 for t in theta):
        raise ValueError("invalid iron fraction, spin or encounter-frame angle")
    x=[np.log(mass),np.log(gamma),b_inf,np.log(v_inf),*cores]
    for w,t,p in zip(omega,np.deg2rad(theta),np.deg2rad(phi)):
        x.extend((w*3600,w*3600*np.sin(t)*np.cos(p),w*3600*np.sin(t)*np.sin(p),w*3600*np.cos(t)))
    if not np.isfinite(x).all():raise ValueError("non-finite impact input")
    return np.array(x,np.float32)


def number(value):
    return float(value) if value not in ("None","nan","") else np.nan


def tables(folder):
    data=[];seen=set()
    for name,digest in TABLES.items():
        path=folder/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError("SPH table checksum mismatch")
        with path.open(newline="") as f:
            for raw in csv.DictReader(f):
                uid=raw["collision_id"]
                if uid in seen:raise ValueError("repeated SPH collision")
                seen.add(uid)
                r={k:number(v) for k,v in raw.items() if k not in ("collision_id","project","sample","edacm_regime")}
                # Verify units of the legacy CSV directly against the same authors' dimensional conversions.
                if abs(r["b_imp"]*r["b_grav"]-r["b_inf"])>1e-7 or abs(np.hypot(1,r["v_inf"])-r["v_imp"])>1e-7:
                    raise ValueError("inconsistent asymptotic impact scales")
                x=features(r["mtotal"],r["gamma"],r["b_inf"],r["v_inf"],[r["targ_core"],r["proj_core"]],
                           [r["targ_omega"],r["proj_omega"]],[r["targ_theta"],r["proj_theta"]],
                           [r["targ_phi"],r["proj_phi"]])
                # The LHS200 table stores some two-clump rows in reverse mass order.
                # Rank by measured mass and carry every property of that same clump with it.
                swapped=r["slr_mass"]>r["lr_mass"]
                if swapped:
                    for key in tuple(r):
                        if key.startswith("lr_"):
                            partner="slr_"+key[3:]
                            if partner in r:r[key],r[partner]=r[partner],r[key]
                m=np.array([r[k] for k in ("lr_mass_norm","slr_mass_norm","debris_mass_norm")])
                if m[1]>m[0]+1e-8:raise ValueError("mass and normalized mass imply different remnant ranks")
                core=np.array([r[k] for k in ("lr_core","slr_core","debris_iron")])
                chemical_measurement=np.isfinite(core)|(m==0)
                fe=np.nan_to_num(core)*m
                initial_fe=(r["targ_core"]+r["gamma"]*r["proj_core"])/(1+r["gamma"])
                quality_mass=np.isfinite(m).all() and np.min(m)>=0 and abs(m.sum()-1)<1e-5
                quality_fe=quality_mass and chemical_measurement.all() and abs(fe.sum()-initial_fe)<=FE_TOLERANCE
                periods=np.array([r["lr_Prot"],r["slr_Prot"]]);w=np.array([r["lr_omega"],r["slr_omega"]])
                count=np.array([r["lr_particles"],r["slr_particles"]])
                ok=np.isfinite(periods)&(periods>0)&(count>=PARTICLE_FLOOR)
                np.testing.assert_allclose(periods[ok]*w[ok]*3600,2*np.pi,rtol=2e-7)
                label=int((count>0).sum())
                data.append(dict(id=uid,suite=raw["sample"],x=x,m=m,fe=fe,initial_fe=initial_fe,
                    mass_ok=quality_mass,fe_ok=quality_fe,closure=abs(fe.sum()-initial_fe),
                    count=label,period_h=periods,spin_ok=ok,nparticles=count,
                    perfect_omega=r["pim_lr_omega"],perfect_fe=r["pim_lr_core"],reranked=swapped))
    return data


class RotatingImpact(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(14));self.register_buffer("scale",torch.ones(14))
        parent=MaterialNet()
        self.rock_layers=parent.layers
        self.register_buffer("rock_mean",parent.mean.clone());self.register_buffer("rock_scale",parent.scale.clone())
        self.rock_adapter=nn.Linear(64,64,bias=False)
        self.body=nn.Sequential(nn.Linear(14,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),
                                nn.Linear(96,64),nn.SiLU())
        self.out=nn.Linear(64,15)

    def forward(self,x,initial_fe):
        gamma=x[:,1].exp();v=x[:,3].exp()
        parent_features=torch.stack(((x[:,0]-torch.log1p(gamma))/math.log(10),x[:,1],x[:,4],x[:,5],
                              .5*torch.log1p(v*v),x[:,2]*v/torch.sqrt(1+v*v)),dim=1)
        inherited=self.rock_layers(((parent_features-self.rock_mean)/self.rock_scale).clamp(-5,5))
        raw=self.out(self.body((x-self.mean)/self.scale)+self.rock_adapter(inherited))
        count=raw[:,:3];paths=[];iron=[]
        # Allocate the incoming iron and silicate separately for each remnant-count branch.
        # The debris reservoir includes all source material not assigned to either large remnant.
        allowed=((False,False,True),(True,False,True),(True,True,True))
        for k in allowed:
            mask=torch.tensor(k,device=x.device)
            f=raw[:,3:6].masked_fill(~mask,-1e6).softmax(1)*initial_fe[:,None]
            sil=raw[:,6:9].masked_fill(~mask,-1e6).softmax(1)*(1-initial_fe[:,None])
            m=f+sil
            swap=m[:,1]>m[:,0]
            paths.append(torch.where(swap[:,None],m[:,[1,0,2]],m))
            iron.append(torch.where(swap[:,None],f[:,[1,0,2]],f))
        spin=raw[:,9:].reshape(-1,2,3)
        middle=spin[:,:,0]
        log_quantiles=torch.stack((middle-F.softplus(spin[:,:,1]),middle,middle+F.softplus(spin[:,:,2])),dim=-1)
        return count,torch.stack(paths,dim=1),torch.stack(iron,dim=1),log_quantiles


def predict(request,path):
    if request.get("material")!="differentiated_iron_granite" or request.get("angle_frame")!="timpe_encounter_plane":
        return dict(status="outside_rotating_impact_material_or_frame")
    first,second=request["bodies"];m=[float(r["mass_earth"]) for r in (first,second)]
    if min(m)<=0 or m[0]<m[1]:raise ValueError("supply target first, then a smaller or equal projectile")
    x=features(sum(m),m[1]/m[0],request["b_infinity_over_nonrotating_radius_sum"],
               request["v_infinity_over_mutual_escape"],[r["core_fraction"] for r in (first,second)],
               [r["spin_rad_s"] for r in (first,second)],[r["spin_polar_deg"] for r in (first,second)],
               [r["spin_azimuth_deg"] for r in (first,second)])
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["schema"]!=SCHEMA:raise ValueError("wrong rotating-impact checkpoint")
    if (x<ck["minimum"].numpy()).any() or (x>ck["maximum"].numpy()).any():
        return dict(status="outside_rotating_impact_training_range")
    model=RotatingImpact();model.load_state_dict(ck["model"]);model.eval()
    bulk=np.average([first["core_fraction"],second["core_fraction"]],weights=m)
    with torch.no_grad():
        count,mass,fe,spin=model(torch.tensor(x[None,:]),torch.tensor([bulk],dtype=torch.float32))
        prob=count.softmax(1)[0].numpy()
    seed=request["draw_seed"]
    if type(seed) is not int:raise ValueError("draw_seed must be an integer")
    k=int(np.random.default_rng(seed).choice(3,p=prob.astype(float)/prob.sum(dtype=float)))
    # Move float32 fractions to physical masses and close the last reservoir in float64.
    fe_alloc=fe[0,k].numpy().astype(float);sil=mass[0,k].numpy().astype(float)-fe_alloc
    fe_alloc*=bulk*sum(m)/fe_alloc.sum();sil*=(1-bulk)*sum(m)/sil.sum()
    periods=spin[0].numpy().copy()
    width=ck["conformal_delta"].numpy();periods[:,0]-=width;periods[:,2]+=width
    return dict(status="conditional_rotating_sph",resolved_large_remnants=k,
                remnant_count_probabilities=prob.tolist(),reservoirs=["largest","second","debris"],
                mass_earth=(fe_alloc+sil).tolist(),iron_mass_earth=fe_alloc.tolist(),silicate_mass_earth=sil.tolist(),
                conditional_period_hours_10_50_90=[np.exp(periods[j]).tolist() if j<k else None for j in range(2)],
                spin_label_scope=f"conditional on a remnant resolved by at least {PARTICLE_FLOOR} author SPH particles",
                spin_pole="unmeasured",source_commit=COMMIT,draw_seed=seed)
