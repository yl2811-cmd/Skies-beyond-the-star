"""Open a versioned KX218B bundle and evaluate the appropriate physical stage."""
import argparse
import hashlib
import json
from pathlib import Path

from material_contact import resolve
from predict_deep_clock import forecast,load_model


def weight(bundle,channel):
    manifest=json.loads(bundle.read_text())
    if channel not in manifest["components"]:raise ValueError(f"{channel} is unavailable in KX218B {manifest['version']}")
    item=manifest["components"][channel]
    path=(bundle.parent/item["file"]).resolve()
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=item["sha256"]:
            raise ValueError(f"checkpoint mismatch for {channel}")
    return path


def whole_clock(bundle):
    from system_forecast import decode_system,forecast_loaded,load_system_model
    base,ck=load_system_model(weight(bundle,"system_clock"))
    conjunction=None
    if "conjunction" in json.loads(bundle.read_text())["components"]:
        from conjunction_clock import load_model as load_conjunction
        conjunction=load_conjunction(weight(bundle,"conjunction"))
    def evaluate_system(system):
        result=forecast_loaded(base,ck,system)
        if conjunction is not None and result["status"]=="whole_system_research_prediction":
            from conjunction_clock import refine
            row,_=decode_system(system,ck.get("named_q_bounds"))
            result=refine(conjunction,row,result)
        return result
    return evaluate_system


def evaluate(bundle,request):
    action=request["action"]
    if action=="first_hill":
        mode=request.get("mode","local")
        if mode not in ("local","published"):raise ValueError("unknown observation window")
        return forecast(load_model(weight(bundle,"clock")),request["system"],mode)
    if action=="physical_contact":
        return resolve(request["event"],weight(bundle,"material"))
    if action=="incoming_hill_pair":
        from sample_flyby import sample
        return sample(request["event"],weight(bundle,"flyby"),weight(bundle,"rubble_calibration"))
    if action=="whole_system_first_event":
        return whole_clock(bundle)(request["system"])
    if action=="rotating_impact":
        from rotating_impact import predict as rotating_impact
        return rotating_impact(request["event"],weight(bundle,"rotating_impact"))
    if action=="advance_orbits":
        from secular_predictor import evaluate_segment
        return evaluate_segment(weight(bundle,"secular_step"),request)
    raise ValueError("unknown KX218B evaluation action")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("request",type=Path)
    p.add_argument("--production",action="store_true",help="require a passing decision for the exact bundle and sealed exam")
    p.add_argument("--decision",type=Path,help="release-gate result from this bundle")
    p.add_argument("--previous",type=Path,help="paired predecessor for production revalidation")
    p.add_argument("--sph-tables",type=Path,help="independent material source tables")
    args=p.parse_args()
    if args.production:
        from benchmark_gate import SEALED,verified_exam
        verified_exam()
        if not args.decision or not args.decision.is_file():p.error("missing production gate decision")
        decision=json.loads(args.decision.read_text())
        from benchmark_gate import CONFIG,sha
        gates=json.loads((CONFIG/"gates.json").read_text())["tests"]
        valid=(decision.get("promoted") is True and decision.get("bundle_sha256")==sha(args.bundle)
               and decision.get("exam_seal_sha256")==SEALED and decision.get("gate_spec_sha256")==sha(CONFIG/"gates.json")
               and set(decision.get("tests",{}))==set(gates) and all(v.get("passed") is True for v in decision["tests"].values()))
        if not valid:p.error("scientific release gate did not pass for this bundle")
        from benchmark_gate import evaluate_release
        fresh=evaluate_release(args.bundle,args.previous,decision["exam_role"],args.sph_tables)
        if not fresh["promoted"]:p.error("current scientific evidence did not reproduce production qualification")
    print(json.dumps(evaluate(args.bundle,json.loads(args.request.read_text())),indent=2,allow_nan=False))
