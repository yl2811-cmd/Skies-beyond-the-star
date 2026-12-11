"""Score actual orbital output from a released bundle separately from theory, a frozen system and direct integration."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize_scalar

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from kx218b import evaluate
from mass_scaling import solar_config
from secular_orbits import initial
from solar_replay import IDS
from solar_siblings import RECIPE,birth
from system_forecast import to_request


def planes(values):
    u,v=values[...,3],values[...,4]
    s=np.hypot(u,v);h=np.sqrt(np.maximum(1-s*s,0))
    return np.stack([2*v*h,-2*u*h,1-2*s*s],axis=-1)


def amd(values,q,normal):
    lam=q*np.sqrt(values[...,0]/(1+q))
    ecc2=np.sum(values[...,1:3]**2,axis=-1)
    projected=planes(values)@normal
    return (lam*(1-np.sqrt(np.maximum(1-ecc2,0))*projected)).sum(-1)/lam.sum(-1)


def peak(t,z):
    """Strongest nonzero complex-vector frequency, independent of any candidate mode."""
    n=min(4096,len(t));grid=np.linspace(t[0],t[-1],n);step=grid[1]-grid[0]
    uniform=np.interp(grid,t,z.real)+1j*np.interp(grid,t,z.imag)
    window=np.hanning(n);centered=uniform-np.average(uniform,weights=window)
    signal=window*centered;power=np.abs(np.fft.fft(signal))
    power[0]=0;idx=int(power.argmax())
    freq=np.fft.fftfreq(n,d=step)[idx];spacing=1/(n*step)
    phase_axis=-2j*np.pi*(grid-grid[0])
    def objective(f):return -abs(np.exp(phase_axis*f)@signal)
    opt=minimize_scalar(objective,bounds=(freq-.8*spacing,freq+.8*spacing),method="bounded",
                        options=dict(xatol=spacing*1e-5))
    return opt.x*1296000.,-opt.fun/window.sum()


def spectral(t,reference,coarse,prediction):
    values=[]
    for group,columns in (("ecc",(1,2)),("inclination",(3,4))):
        def vectors(data):return data[:,:,columns[0]]+1j*data[:,:,columns[1]]
        fine,other,model=map(vectors,(reference,coarse,prediction))
        for j in range(fine.shape[1]):
            fr,amp=peak(t,fine[:,j])
            if amp<.005:continue
            fc,_=peak(t,other[:,j]);mid=len(t)//2
            f1,_=peak(t[:mid+1],fine[:mid+1,j]);f2,_=peak(t[mid:],fine[mid:,j])
            # Require at least two complete cycles and reproducibility between windows and direct step sizes.
            resolved=(abs(fr)*(t[-1]-t[0])/1296000.>=2 and
                      max(abs(fr-fc),abs(fr-f1),abs(fr-f2))<=.375)
            fm,_=peak(t,model[:,j])
            values.append(dict(channel=group,planet=j,amplitude=float(amp),direct_arcsec_yr=fr,
                model_arcsec_yr=fm,resolved=bool(resolved),abs_error_arcsec_yr=abs(fm-fr),
                reference_spread_arcsec_yr=max(abs(fr-fc),abs(fr-f1),abs(fr-f2))))
    return values


def state_errors(pred,ref,q):
    weight=q*np.sqrt(ref[0,:,0]/(1+q))*np.sqrt(1-np.sum(ref[0,:,1:3]**2,axis=1))
    normal=(planes(ref[0])*weight[:,None]).sum(0);normal/=np.linalg.norm(normal)
    E=np.linalg.norm(pred[:,:,1:3],axis=2);R=np.linalg.norm(ref[:,:,1:3],axis=2)
    I=np.linalg.norm(planes(pred)[:,:,:2],axis=2);J=np.linalg.norm(planes(ref)[:,:,:2],axis=2)
    vector=float(np.sqrt(np.mean((pred[:,:,1:5]-ref[:,:,1:5])**2)))
    return dict(e_rms_max_planet=float(np.max(abs(np.sqrt(np.mean(E*E,0))-np.sqrt(np.mean(R*R,0))))),
                sini_rms_max_planet=float(np.max(abs(np.sqrt(np.mean(I*I,0))-np.sqrt(np.mean(J*J,0))))),
                amd_max=float(np.max(abs(amd(pred,q,normal)-amd(ref,q,normal)))),vector_rmse=vector)


def ephemeris(bundle,exam,rules):
    cfg=solar_config(exam);cfg["forces"]="solar_1pn";epochs=rules["years"]
    ids=[str(i) for i in IDS[1:]]
    target=np.stack([np.stack([np.subtract(exam["states"][str(y)][k][:3],exam["states"][str(y)]["10"][:3])
                              for k in ids]) for y in epochs])/exam["au_km"]
    a,_,_=initial(cfg);result={}
    outputs={}
    for mode in ("theory","learned","auto"):
        t0=time.monotonic()
        out=evaluate(bundle,dict(action="advance_orbits",mode=mode,system=cfg,years_from_epoch=epochs))
        if "positions_au" not in out:return dict(passed=False,status=out["status"],scored_planets=0)
        outputs[mode]=out
        pos=np.asarray(out["positions_au"]);dr=np.linalg.norm(pos-target,axis=2)/a[None,:]
        result[mode]=dict(by_planet_max_position_error_over_axis=dict(zip(out["ids"],dr.max(0).tolist())),
                    max_position_error_over_axis=float(dr.max()),seconds=time.monotonic()-t0,
                    direct_time_fraction=out["direct_time_fraction"],solver=out["solver"])
    threshold=rules["maximum_scaled_position_error"]
    within=result["learned"]["max_position_error_over_axis"]<=threshold
    within &= (result["learned"]["max_position_error_over_axis"]-result["theory"]["max_position_error_over_axis"]
               <=rules["maximum_regression_in_scaled_position"])
    within &= outputs["learned"]["learned_time_fraction"]>=rules["required_inference_fraction"]
    ref=json.loads((ROOT/"results/solar-benchmark-v1/short-ephemeris.json").read_text())
    numerical=max(ref["same_physics_solver_distance_km"][str(y)][name]/(exam["au_km"]*axis)
                  for y in epochs for name,axis in zip(outputs["learned"]["ids"],a))
    within &= numerical<=threshold*rules["reference_solver_difference_fraction_of_epsilon"]
    # Other required ephemeris diagnostics are filled from the same eight physical states.
    angle=[];ecc=[]
    from solar_replay import elements
    from formation_births import MU_SUN
    pred=np.asarray(outputs["learned"]["orbits"])
    for iy,y in enumerate(epochs):
        for ix,k in enumerate(ids):
            c=np.subtract(exam["states"][str(y)][k],exam["states"][str(y)]["10"])/exam["au_km"]
            _,evec,pole=elements(c,MU_SUN,exam["gm_km3_s2"][k]/exam["gm_km3_s2"]["10"])
            node=np.arctan2(pole[0],-pole[1]);nvec=np.array([np.cos(node),np.sin(node),0.])
            dot=evec@nvec;other=evec@np.cross(pole,nvec)
            ecc.append(abs(complex(dot,other)*np.exp(1j*node)-complex(*pred[iy,ix,1:3])))
            h=planes(pred[iy,ix])
            angle.append(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(pole,h)),pole@h))*3600)
    within &= max(ecc)<=rules["maximum_eccentricity_vector_error"] and max(angle)<=rules["maximum_pole_error_arcsec"]
    return dict(passed=bool(within),scored_planets=8,epochs=epochs,expected="DE440s",scores=result,
                eccentricity_vector_max=max(ecc),pole_max_arcsec=max(angle),position_limit=threshold,
                largest_same_physics_solver_difference_over_axis=numerical,
                direct_only_predictions_credited_to_learned=0)


def from_modern(v):
    evec=v[:,:,1:4];pole=v[:,:,4:7];node=np.arctan2(pole[:,:,0],-pole[:,:,1])
    line=np.stack([np.cos(node),np.sin(node),np.zeros_like(node)],axis=-1)
    e=(np.sum(evec*line,axis=-1)+1j*np.sum(evec*np.cross(pole,line),axis=-1))*np.exp(1j*node)
    i=np.sqrt(np.clip((1-pole[:,:,2])/2,0,1))*np.exp(1j*node)
    return np.stack([v[:,:,0],e.real,e.imag,i.real,i.imag,np.zeros_like(node)],axis=-1)


def modern_series(folder,horizon):
    ts=[];vals=[]
    for path in sorted(folder.glob("through-*.npz")):
        with np.load(path) as f:
            v=f["years"];keep=(v<=horizon)&(v>(ts[-1] if ts else -1))
            ts.extend(v[keep].tolist());vals.extend(f["orbits"][keep])
        if ts and ts[-1]>=horizon:break
    if not ts or ts[-1]<horizon:return None
    return np.asarray(ts),from_modern(np.stack(vals))


def compare(bundle,cfg,t,ref,numeric):
    # Use the same sample epochs for all predictors; direct reference receives no model credit.
    a,q,b0=initial(cfg);result={}
    result["frozen"]=state_errors(np.broadcast_to(b0,ref.shape),ref,q)
    result["direct_solver_noise"]=state_errors(numeric,ref,q)
    for mode in ("theory","learned"):
        st=time.monotonic()
        out=evaluate(bundle,dict(action="advance_orbits",mode=mode,system=cfg,years_from_epoch=t.tolist()))
        if "orbits" not in out:return dict(status=out["status"])
        metrics=state_errors(np.asarray(out["orbits"]),ref,q)
        if mode=="learned":metrics["peaks"]=spectral(t,ref,numeric,np.asarray(out["orbits"]))
        metrics.update(seconds=time.monotonic()-st,direct_time_fraction=out["direct_time_fraction"],
                       solver=out["solver"])
        result[mode]=metrics
    return result


def suite(bundle,exam,rules):
    base=ROOT/"results";cfg=solar_config(exam);cfg["forces"]="solar_1pn"
    all_scores={};status=[];resolved_per_horizon={}
    for t in rules["times_year"]:
        dirs=[base/"solar-benchmark-v1"/("modern-%d-gr"%k) for k in (128,256)]
        pair=[modern_series(d,t) for d in dirs]
        if any(v is None for v in pair):status.append(f"modern {t} reference pending");continue
        tt,ref=pair[1]
        if not np.array_equal(tt,pair[0][0]):raise ValueError("modern time grids differ")
        modern=compare(bundle,cfg,tt,ref,pair[0][1])
        siblings={}
        folder=base/"secular-siblings-v1";recipe=json.loads(RECIPE.read_text());reg=recipe["secular_test_seeds"]
        for seed in range(reg["start"],reg["start"]+reg["count"]):
            paths=[folder/f"secular_test-{seed}-{k}-{t}.npz" for k in (32,64)]
            if not all(p.exists() for p in paths):continue
            with np.load(paths[0]) as n,np.load(paths[1]) as f:
                if any(np.isfinite(a["first_overlap_year"]) for a in (n,f)):
                    siblings[str(seed)]=dict(status="encounter during requested segment");continue
                if max(np.max(np.abs(a["relative_drift"])) for a in (n,f))>2e-7:
                    siblings[str(seed)]=dict(status="direct reference drift");continue
                r=birth(recipe,seed,"wide_control");sc=to_request(r);unit=r["inner_axis_au"]
                ref=f["orbits"].copy();ref[:,:,0]*=unit;num=n["orbits"].copy();num[:,:,0]*=unit
                delta=np.max(abs(n["time_years"]-f["time_years"]))
                if delta>.025:raise ValueError("mismatched sample time")
                siblings[str(seed)]=compare(bundle,sc,f["time_years"],ref,num)
        completed=[v for v in siblings.values() if "learned" in v]
        all_scores[str(t)]=dict(modern=modern,siblings=siblings,completed=len(completed),attempted=len(siblings))
        if len(completed)<rules["required_synthetic_families"]:status.append(f"{t}: insufficient converged families")
        resolved_per_horizon[str(t)]=0
        for group in [modern]+completed:
            if "learned" not in group:status.append(f"{t}: missing model output");continue
            l=group["learned"]
            if l["e_rms_max_planet"]>rules["max_e_rms_error"] or l["sini_rms_max_planet"]>rules["max_sini_rms_error"]:
                status.append(f"{t}: e/i amplitude")
            if l["amd_max"]>rules["max_normalized_amd_absolute_error"]:status.append(f"{t}: AMD")
            if l["vector_rmse"]>(1.-rules["minimum_vector_rmse_gain_vs_frozen"])*group["frozen"]["vector_rmse"]:
                status.append(f"{t}: frozen comparison")
            peaks=[p for p in l["peaks"] if p["resolved"]]
            resolved_per_horizon[str(t)]+=len(peaks)
            if not peaks:status.append(f"{t}: insufficient coherent frequency resolution")
            if any(p["abs_error_arcsec_yr"]>rules["max_frequency_error_arcsec_year"] for p in peaks):
                status.append(f"{t}: frequency error")
            theory=group["theory"]
            if (l["e_rms_max_planet"]-theory["e_rms_max_planet"]>rules["max_e_rms_regression"] or
                l["sini_rms_max_planet"]-theory["sini_rms_max_planet"]>rules["max_sini_rms_regression"]):
                status.append(f"{t}: worse than analytic control")
    return dict(passed=not status,status="scored model and analytic controls",failures=sorted(set(status)),
                resolved_frequency_measurements=resolved_per_horizon,scores=all_scores)
