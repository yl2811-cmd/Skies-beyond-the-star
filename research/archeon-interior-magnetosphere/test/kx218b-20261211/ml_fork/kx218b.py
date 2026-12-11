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
        from system_forecast import forecast as system_forecast
        return system_forecast(weight(bundle,"system_clock"),request["system"])
    if action=="rotating_impact":
        from rotating_impact import predict as rotating_impact
        return rotating_impact(request["event"],weight(bundle,"rotating_impact"))
    raise ValueError("unknown KX218B evaluation action")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("request",type=Path)
    args=p.parse_args()
    print(json.dumps(evaluate(args.bundle,json.loads(args.request.read_text())),indent=2,allow_nan=False))
