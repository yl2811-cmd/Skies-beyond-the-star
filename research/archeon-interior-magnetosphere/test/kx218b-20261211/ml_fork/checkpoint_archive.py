"""Keep an independent, content-addressed copy before updating a working checkpoint."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile


def archive(path):
    payload=path.read_bytes()
    digest=hashlib.sha256(payload).hexdigest()
    folder=path.parent/"weight-archive"
    folder.mkdir(exist_ok=True)
    target=folder/(digest+".pt")
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"damaged archived checkpoint: {target}")
        return target
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as handle:
        temporary=Path(handle.name)
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        if hashlib.sha256(temporary.read_bytes()).hexdigest()!=digest:
            raise IOError("checkpoint archive failed verification")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


if __name__=="__main__":
    print(archive(Path(sys.argv[1])))
