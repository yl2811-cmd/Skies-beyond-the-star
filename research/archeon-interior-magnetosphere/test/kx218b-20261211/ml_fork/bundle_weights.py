"""Verify each model component against its release manifest before loading it."""
import hashlib
import json


def weight(bundle,channel):
    manifest=json.loads(bundle.read_text())
    if channel not in manifest["components"]:raise ValueError(f"{channel} is unavailable in KX218B {manifest['version']}")
    item=manifest["components"][channel]
    path=(bundle.parent/item["file"]).resolve()
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=item["sha256"]:
            raise ValueError(f"checkpoint mismatch for {channel}")
    return path
