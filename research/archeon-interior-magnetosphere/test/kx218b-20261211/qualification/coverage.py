"""Recompute the first coverage table from the per-family numerical and source receipts."""
import collections
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

from orbit_pilot import ATLAS,PIVOT,TOL,PRECISION
import numpy as np
import platform
import rebound
import scipy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_audit(path):
    """Table 2 efficiencies use impactor mass; express conservation in total-mass units."""
    records = []
    for s in path.read_text().splitlines():
        if len(s)<222 or not s[9:12].strip().isdigit():
            continue
        gamma = float(s[25:33])
        row = dict(id=[s[:8].strip(),int(s[9:12])],regime=int(s[68]),m_earth=float(s[13:24]))
        for name,(i,j,k) in {"end":(70,81,91),"first":(192,203,213)}.items():
            lr,sr,debris = float(s[i:i+10]),float(s[j:j+9]),float(s[k:k+9])
            frac = [(1+lr*gamma)/(1+gamma),(1+sr)*gamma/(1+gamma),debris*gamma/(1+gamma)]
            # A data-quality flag only: neither numerical tolerance is an SPH uncertainty.
            residual = abs(sum(frac)-1)
            row[name] = dict(fractions=frac,closure=residual,eligible=(
                residual<=1e-5 and min(frac)>=0 and (name=="first" or row["regime"]!=3)))
        records.append(row)
    assert len(records)==len({tuple(r["id"]) for r in records})==1250
    return dict(source="https://doi.org/10.3847/PSJ/ad2178",sha256=sha(path),rows=len(records),
                sets=dict(collections.Counter(r["id"][0] for r in records)),
                mass_range_earth=[min(r["m_earth"] for r in records),max(r["m_earth"] for r in records)],
                regimes=dict(collections.Counter(r["regime"] for r in records)),
                max_fraction_residual={k:max(r[k]["closure"] for r in records) for k in ("first","end")},
                eligible_by_phase={k:sum(r[k]["eligible"] for r in records) for k in ("first","end")},
                rejected_by_phase={k:[r["id"] for r in records if not r[k]["eligible"]] for k in ("first","end")})


def summary(rows):
    good = [r for r in rows if r["mask"]["first_hill"]]
    return dict(n=len(rows),accepted=len(good),encounters=sum(r["pair"] is not None for r in good),
                censored=sum(r["event"]=="right_censored" for r in good),
                already_inside=sum(r["event"]=="inside_at_birth" for r in rows),
                max_ref_state_error=max((r["state_error"] for r in good),default=None),
                max_tracer_delta=max((r["massless_delta"] for r in good if r["massless_delta"] is not None),default=None),
                median_case_wall_s=median(r["seconds"] for r in rows))


def main(root):
    pilot,extension = [[json.loads(s) for s in (root/name).read_text().splitlines()]
                       for name in ("orbits.jsonl","extension.jsonl")]
    assert len({r["id"] for r in pilot+extension})==len(pilot)+len(extension)
    groups = {"original":lambda r:r["family"]=="original","atlas":lambda r:ATLAS in r["mass"],
              "pivot_below":lambda r:.8*PIVOT in r["mass"],"pivot_above":lambda r:1.2*PIVOT in r["mass"],
              "q_1e-20":lambda r:1e-20 in r["mass"],"q_1e-2":lambda r:.01 in r["mass"]}
    local = json.loads((root/"passages.json").read_text())
    model = json.loads((root/"hill-training.json").read_text())
    assert model["data_sha256"]==sha(root/"extension.jsonl") and model["weights_sha256"]==sha(root/"hill.pt")
    assert all(r["mask"]["conditional_geometry"] for r in local)
    assert all(r["mask"]["fragments"] is False for r in pilot+extension)
    standard,tight=[[json.loads(s) for s in (root/name).read_text().splitlines()]
                    for name in ("long-check.jsonl","long-tight.jsonl")]
    assert all(a["id"]==b["id"] and a["cartesian"]==b["cartesian"] and a["mass"]==b["mass"]
               for a,b in zip(standard,tight,strict=True))
    assert not {r["id"] for r in tight} & {r["id"] for r in pilot+extension}
    def long_group(samples):
        good=[r for r in samples if r["mask"]["first_hill"]]
        return dict(**summary(samples),late_entries=sum(bool(r["pair"]) and r["observed_periods"]>16 for r in good))
    source=root.parents[1]
    sources=list(source.glob("*/*.py"))
    out=dict(units="Cartesian states in a1 and sqrt(G Mstar/a1); times in inner periods except case wall seconds",
        environment=dict(platform=platform.platform(),machine=platform.machine(),python=sys.version,
                         scipy=scipy.__version__,numpy=np.__version__,rebound=rebound.__version__),
        source_sha256={str(p.relative_to(source)):sha(p) for p in sorted(sources)},
        tolerances=TOL,integration_settings=PRECISION,pilot=summary(pilot),extension=summary(extension),
        long_check=dict(standard=long_group(standard),tight=long_group(tight),
                        by_family={f:long_group([r for r in tight if r["family"]==f]) for f in sorted({r["family"] for r in tight})},
                        both_accepted_event_disagreement=[a["id"] for a,b in zip(standard,tight)
                        if a["mask"]["first_hill"] and b["mask"]["first_hill"] and (a["event"],a["pair"])!=(b["event"],b["pair"])]),
        coverage={k:summary([r for r in pilot if fn(r)]) for k,fn in groups.items()},
        material_source=table_audit(root/"psjad2178t2_mrt.txt"),
        conditional_geometry=dict(n=len(local),max_time_error=max(r["time_error_over_flight"] for r in local)),
        data_files={p.name:sha(p) for p in sorted(root.iterdir()) if p.suffix in (".txt",".jsonl",".pt")
                    or p.name in ("passages.json","upstream.json","hill-training.json","hill-holdout.json")})
    (root/"coverage.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    archived=root/"weight-archive"/(model["weights_sha256"]+".pt")
    if not archived.is_file() or sha(archived)!=model["weights_sha256"]:
        raise ValueError("missing verified rollback checkpoint")
    release=dict(stage="orbit-pilot-v1",scope="isolated undamped Newtonian trio, first Hill entry by 16 inner periods",
                 source_sha256=out["source_sha256"], environment=out["environment"],
                 checkpoint=dict(sha256=model["weights_sha256"],local_archive=str(archived.relative_to(root))),
                 artifact_sha256=out["data_files"],coverage=out["coverage"],long_check=out["long_check"]["tight"],
                 deep_regressor_auc=json.loads((root/"upstream.json").read_text())["original_instability"]["auc"],
                 excluded_from_weights=["root09","long-check","long-tight","passages","SPH material outcomes"])
    (root/"stage.json").write_text(json.dumps(release,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:out[k] for k in ("pilot","extension")}))


if __name__=="__main__":
    main(Path(sys.argv[1]))
