"""Two long-period risks for an explicitly generated birth from the registered independent-spacing prior."""
import json
from pathlib import Path
import hashlib
import numpy as np
from scipy.special import expit,logit
from compact_whole_clock import architecture_features,evaluate as early
from system_forecast import load_system_model,to_request


def extension(coeff,base,features):
    x=np.r_[logit(np.clip(base,1e-5,1-1e-5)),features]
    v=np.clip((x-np.asarray(coeff['mean']))/np.asarray(coeff['scale']),-5,5)
    w=np.asarray(coeff['coef']);h=expit(w[:,0]+w[:,1:]@v)
    return 1-(1-np.clip(base,1e-5,1-1e-5))*np.cumprod(1-h)


def predictor(parent,late,design):
    import sys
    qdir=Path(__file__).resolve().parents[1]/'qualification'
    if str(qdir) not in sys.path:sys.path.insert(0,str(qdir))
    from compact_whole_reference import opening
    frozen=json.loads(late.read_text());spec=json.loads(design.read_text());net,ck=load_system_model(parent)
    if frozen['parent_sha256']!=hashlib.sha256(parent.read_bytes()).hexdigest() or ck['compact_design']!=spec:raise ValueError('wrong compact design or parent')
    def call(req):
        if set(req)!={'prior','seed'} or req['prior']!='independent_compact_32_plus_2':
            return dict(status='outside_registered_random_spacing_ensemble')
        seed=req['seed']
        if type(seed)!=int or not 0<=seed<2**32:raise ValueError('seed must be a 32-bit unsigned integer')
        row=opening(seed,spec,'random_spacings');cfg=to_request(row)
        resp=early(net,ck,cfg,False)
        if resp['status']!='whole_system_research_prediction':return dict(status=resp['status'],reason=resp.get('reason'),seed=seed)
        base=resp['cumulative_first_event_probability'][resp['edges'].index(256)]
        result=extension(frozen['coefficients'],base,architecture_features(cfg))
        return dict(status='conditional_long_random_spacing_clock',seed=seed,conditioning_P=1,
            horizons_P=[1024,4096],cumulative_risk=result.tolist(),parent_256P_diagnostic=base,
            scope='Distribution-specific first Hill encounter or earlier physical contact in a generated gas-free 34-body architecture.')
    return call


if __name__=='__main__':
    import argparse,torch
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('continuation',type=Path)
    p.add_argument('design',type=Path);p.add_argument('seed',type=int);a=p.parse_args();torch.set_num_threads(1)
    fun=predictor(a.parent,a.continuation,a.design)
    print(json.dumps(fun(dict(prior='independent_compact_32_plus_2',seed=a.seed)),allow_nan=False))
