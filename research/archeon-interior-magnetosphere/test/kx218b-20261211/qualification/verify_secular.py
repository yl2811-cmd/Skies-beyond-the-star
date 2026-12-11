"""Check between-event propagation, unit similarity and theory/ML attribution at the public bundle entry."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from verify_system_clock import assemble
from kx218b import evaluate
from mass_scaling import restar,solar_config
from secular_exam import amd
from secular_orbits import initial
from solar_siblings import RECIPE,birth
from system_forecast import to_request


def verify():
    root=ROOT/"results/secular-orbits-v8";path=root/"secular.npz"
    report=json.loads((root/"secular-training.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==report["sha256"]
    if report["trained_on_real_solar"]:raise ValueError("modern exam leaked into training")
    bundle=assemble(root.parent/"system-clock-v7/bundle.json",root,"0.8.0",dict(secular_step=path))
    recipe=json.loads(RECIPE.read_text());cfg=to_request(birth(recipe,recipe["seed_sets"]["validation"]["start"],"wide_control"))
    cfg=restar(cfg,1.);x,q,orb=initial(cfg)
    req=dict(action="advance_orbits",mode="learned",system=cfg,years_from_epoch=[0,1000,100000])
    tested=evaluate(bundle,req);assert tested["status"]=="research_secular_segment"
    vals=np.array(tested["orbits"]);np.testing.assert_allclose(vals[0],orb,atol=3e-13)
    fixed=amd(vals,q,np.array([0,0,1.]));change=float(np.max(abs(fixed-fixed[0])))
    assert change<2e-14
    twin=evaluate(bundle,dict(req,system=restar(cfg,.91),years_from_epoch=(np.array(req["years_from_epoch"])/np.sqrt(.91)).tolist()))
    scale_error=float(np.max(abs(vals[:,:,:5]-np.array(twin["orbits"])[:,:,:5])))
    assert scale_error<1e-9
    theory=evaluate(bundle,dict(req,mode="theory"));assert theory["direct_time_fraction"]==tested["direct_time_fraction"]==0
    maximum_difference=float(np.max(abs(vals[:,:,1:5]-np.array(theory["orbits"])[:,:,1:5])))
    if report["shrinkage"]>0 and maximum_difference==0:raise ValueError("the learned correction never participated")
    exam=json.loads((root.parent/"solar-benchmark-v1/de440s.json").read_text());solar=solar_config(exam)
    short=evaluate(bundle,dict(req,mode="auto",system=solar,years_from_epoch=[0.,1.]))
    assert short["solver"]=="direct_ias15" and short["learned_time_fraction"]==0.
    (root/"example-request.json").write_text(json.dumps(req,indent=2)+"\n")
    stage=dict(version="0.8.0",sha256=report["sha256"],orbit_outputs=len(tested["ids"]),
               normalized_amd_drift=change,similarity_vector_error=scale_error,learned_vs_theory_max_vector_difference=maximum_difference,
               short_auto_backend=short["solver"],production=False)
    (root/"stage.json").write_text(json.dumps(stage,indent=2)+"\n");print(json.dumps(stage))


if __name__=="__main__":verify()
