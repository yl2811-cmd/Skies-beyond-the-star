"""Evaluate a versioned whole-system clock from the physical birth orbits."""
import argparse
import json
from pathlib import Path
from bundle_weights import weight


def whole_clock(bundle):
    from system_forecast import decode_system,forecast_loaded,load_system_model
    base,ck=load_system_model(weight(bundle,"system_clock"))
    conjunction=None
    contract=json.loads(bundle.read_text());components=contract["components"];composition="cap_at_64P"
    if "clock_coupling" in components:
        composition=json.loads(weight(bundle,"clock_coupling").read_text())["composition"]
    if "conjunction" in components:
        from conjunction_clock import load_model as load_conjunction
        conjunction=load_conjunction(weight(bundle,"conjunction"))
    def evaluate_system(system):
        if contract.get("release_scope")=="undamped_solar_sibling_clock":
            from conjunction_clock import eligible
            row,reason=decode_system(system,ck.get("named_q_bounds"))
            if reason or not eligible(row) or system.get("forces","newtonian")!="newtonian":
                return dict(status="outside_scoped_clock",reason=reason or "requires the registered undamped eight-body sibling configuration")
        result=forecast_loaded(base,ck,system)
        if conjunction is not None and result["status"]=="whole_system_research_prediction":
            from conjunction_clock import refine
            row,_=decode_system(system,ck.get("named_q_bounds"))
            result=refine(conjunction,row,result,composition)
        return result
    return evaluate_system


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("request",type=Path);a=p.parse_args()
    req=json.loads(a.request.read_text());print(json.dumps(whole_clock(a.bundle)(req.get("system",req)),allow_nan=False))
