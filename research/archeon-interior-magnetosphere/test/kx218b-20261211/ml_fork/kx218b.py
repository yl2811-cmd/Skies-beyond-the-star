"""Open a versioned KX218B bundle and evaluate the appropriate physical stage."""
import argparse
import hashlib
import json
from pathlib import Path

from material_contact import resolve
from predict_deep_clock import forecast,load_model


def weight(bundle,channel):
    manifest=json.loads(bundle.read_text())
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
    raise ValueError("expected first_hill or physical_contact")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("request",type=Path)
    args=p.parse_args()
    print(json.dumps(evaluate(args.bundle,json.loads(args.request.read_text())),indent=2,allow_nan=False))
