"""Evaluate a candidate, fail closed on absent evidence, and emit a reproducible release decision."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ml_fork"))
from kx218b import weight
from system_forecast import forecast_loaded,load_system_model,to_request
from mass_scaling import evaluate_scaling,solar_config


SEALED="7e2260bb87c29ebcd8ff77583a0d575adba1dd9a8fd1807b5cbb1b170dacec19"
CONFIG=Path(__file__).parent/"benchmark_v1"
RESULT=ROOT/"results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_exam():
    seal=RESULT/"benchmark-births-v1/seal.json"
    if sha(seal)!=SEALED:raise ValueError("unexpected frozen exam revision")
    frozen=json.loads(seal.read_text())
    for name,expected in frozen["inputs"].items():
        source=(RESULT/"solar-benchmark-v1/de440s.json" if name=="solar_ephemeris" else
                CONFIG/name if name.endswith(".json") else CONFIG.parent/name)
        if sha(source)!=expected:raise ValueError(f"sealed item changed: {name}")
    return json.loads((CONFIG/"gates.json").read_text()),json.loads((CONFIG/"siblings.json").read_text())


def get_rows(role,recipe):
    extra=role=="replication_exam_only"
    path=RESULT/"sibling-benchmark-v1"/("independent-16P.jsonl" if extra else f"{role}.jsonl")
    if not path.exists():return None
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if extra:
        specfile=CONFIG/"sibling-replication.json";extra_digest=sha(specfile)
        if extra_digest!="4ec9d308c23e9841a222b60bd5f7b17426ac4f26c8f48dc493e3a4a193ddca08":raise ValueError("replication spec changed")
        spec=json.loads(specfile.read_text());begin=spec["start_seed"];end=begin+spec["families"]
        if any(r["replication_sha256"]!=extra_digest for r in rows):raise ValueError("replication row provenance")
    else:
        rule=recipe["seed_sets"][role];begin=rule["start"];end=begin+rule["count"]
    expected={(i,v) for i in range(begin,end) for v in recipe["variants"]}
    if len(rows)!=len(expected) or {(r["seed"],r["layout"]) for r in rows}!=expected:
        raise ValueError(f"wrong {role} families")
    digest=sha(CONFIG/"siblings.json")
    if any(r["recipe_sha256"]!=digest or r["exam_role"]!=role or r["source"]!="synthetic_8body_direct" for r in rows):
        raise ValueError("unregistered family or swapped dataset")
    return rows


def cohort_ci(values,seeds,tail,resamples,rng):
    keys,idx=np.unique(seeds,return_inverse=True)
    draws=rng.integers(len(keys),size=(resamples,len(keys)))
    sums=np.bincount(idx,weights=values);n=np.bincount(idx)
    sample=sums[draws].sum(1)/n[draws].sum(1)
    return np.quantile(sample,[tail,1-tail]).tolist()


def prepare_clock(bundle):
    return (load_system_model(weight(bundle,"system_clock"))
            if "system_clock" in json.loads(bundle.read_text())["components"] else None)


def siblings(bundle,previous,rules,recipe,role):
    spec=rules["tests"]["siblings"];test=get_rows(role,recipe);train=get_rows("train",recipe)
    if test is None:return dict(passed=False,status="reference integration incomplete",role=role)
    model=prepare_clock(bundle);previous_model=prepare_clock(previous) if previous else None
    items=[];statuses=Counter()
    for row in test:
        r=row["records"].get("active")
        if r is None or r["known_any"][0]!=0:continue
        cfg=to_request(row)
        out=forecast_loaded(*model,cfg) if model else dict(status="missing whole-system action")
        statuses[out["status"]]+=1
        prior=forecast_loaded(*previous_model,cfg) if previous_model else {}
        items.append(dict(seed=row["seed"],variant=row["layout"],truth=dict(zip(row["edges"],r["known_any"])),
            cause=dict(zip(row["edges"],r["known_cause"])),pred=dict(zip(out.get("edges",[]),out.get("cumulative_first_event_probability",[]))),
            previous=dict(zip(prior.get("edges",[]),prior.get("cumulative_first_event_probability",[])))))
    result={};failed=[]
    base_seeds={r["seed"] for r in test}
    if len(base_seeds)<spec["required_test_families"]:failed.append("insufficient independent births")
    # Familywise intervals for the three pooled horizon claims (two-sided bias and paired Brier).
    tail=(1-rules["confidence"])/(2*len(spec["times_P"])*3)
    for edge in ([16] if role=="replication_exam_only" else spec["times_P"]):
        known=[r for r in items if r["truth"][edge] is not None]
        usable=[r for r in known if edge in r["pred"]]
        pos={r["seed"] for r in usable if r["truth"][edge]==1}
        neg={r["seed"] for r in usable if r["truth"][edge]==0}
        coverage=len(usable)/max(len(known),1);issues=[]
        if coverage<spec["minimum_supported_fraction"]:issues.append("coverage")
        if len(pos)<spec["minimum_positive_families"]:issues.append("positive families")
        if len(neg)<spec["minimum_negative_families"]:issues.append("negative families")
        if len(known)<(1-rules["max_incomplete_fraction"])*len(items):issues.append("reference completeness")
        disagreement=sum(r["truth"][edge]==1 and r["cause"][edge] is None for r in known)/max(1,sum(r["truth"][edge]==1 for r in known))
        if disagreement>spec["max_first_event_type_disagreement_fraction"]:issues.append("reference event type disagreement")
        stat=dict(known=len(known),served=len(usable),positive_families=len(pos),negative_families=len(neg),
                  fraction=coverage,reference_type_disagreement=disagreement)
        if usable and train:
            labels=[r["records"]["active"]["known_any"][r["edges"].index(edge)] for r in train
                    if r["records"].get("active",{}).get("known_any",[None])[0]==0]
            constant=float(np.mean([v for v in labels if v is not None]))
            seeds=np.array([r["seed"] for r in usable]);prob=np.array([r["pred"][edge] for r in usable])
            y=np.array([r["truth"][edge] for r in usable]);loss=(prob-y)**2;base=(constant-y)**2
            prev=np.array([r["previous"].get(edge,constant) for r in usable]);rng=np.random.default_rng(rules["bootstrap_seed"]+edge)
            args=(seeds,tail,rules["bootstrap_resamples"],rng)
            bias=cohort_ci(prob-y,*args);br=cohort_ci(loss,*args)
            delta=cohort_ci(loss-(prev-y)**2,*args);gain=cohort_ci(loss-base,*args)
            stat.update(predicted=float(prob.mean()),observed=float(y.mean()),brier=float(loss.mean()),brier_ci=br,
                        signed_bias_ci=bias,paired_regression_ci=delta,vs_constant_ci=gain)
            if max(abs(v) for v in bias)>spec["absolute_probability_bias"]:issues.append("bias")
            if br[1]>spec["maximum_brier"]:issues.append("absolute Brier")
            if delta[1]>spec["maximum_brier_regression"]:issues.append("Brier regression")
            if gain[1]>spec["maximum_loss_against_constant_baseline"]:issues.append("no demonstrated gain over constant")
        elif not train:issues.append("independent training-frequency baseline pending")
        group_cov={}
        for v in recipe["variants"]:
            group=[r for r in known if r["variant"]==v]
            group_cov[v]=sum(edge in r["pred"] for r in group)/max(1,len(group))
            if group_cov[v]<spec["minimum_supported_fraction"]:issues.append("coverage/"+v)
        stat.update(issues=issues,variant_coverage=group_cov);result[str(edge)]=stat
        failed+=issues
    return dict(passed=not failed,status="scored",role=role,rows=len(test),birth_families=len(base_seeds),
                after_context=len(items),statuses=dict(statuses),scores=result,failures=sorted(set(failed)))


def scaling(bundle,exam,rules):
    result=evaluate_scaling(bundle,exam);spec=rules["tests"]["mass_scaling"]
    rows=result["point_mass"]
    numeric=max(r["dimensionless_max_abs"] for r in rows)
    pscale=max(r["predicted_period_scale_relative_error"] for r in rows)
    errors=[r["model_probability_error"] for r in rows if r["model_probability_error"] is not None]
    ok=numeric<=spec["maximum_abs_dimensionless_state_difference_16P"] and pscale<=spec["max_period_scale_relative_error"]
    good_models=len(errors)>=spec["required_families"] and max(errors,default=1.)<=spec["max_probability_difference"]
    return dict(passed=bool(ok and good_models),point_mass_numeric_pass=bool(ok),max_state_error=numeric,
        max_period_relative_error=pscale,model_served=len(errors),total=len(rows),max_probability_delta=max(errors,default=None),
        details=result)


def spin_material(bundle,rules,table_root):
    if not table_root:return dict(passed=False,status="independent SPH tables unspecified")
    from rotating_impact import RotatingImpact,tables
    from train_rotating_impact import arrays,scores
    path=weight(bundle,"rotating_impact")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    candidate=RotatingImpact();candidate.load_state_dict(ck["model"]);candidate.eval()
    rows=[r for r in tables(table_root) if r["suite"] in ("12D_LHS200","12D_LHS500")]
    db=arrays(rows,"cpu");p,m,f,logq=scores(candidate,db)
    spec=rules["tests"]["spin_material"];seen=[]
    for cohort in ("12D_LHS200","12D_LHS500"):
        selected=np.array([r["suite"]==cohort for r in rows]);coverage=[]
        for j in (0,1):
            v=selected&db["spin_ok"][:,j].numpy()
            lp=np.log(db["period_h"][v,j].numpy());a,b,c=logq[v,j].T;w=float(ck["conformal_delta"][j])
            hit=float(np.mean((lp>=a-w)&(lp<=c+w)));factor=float(np.exp(np.median(np.abs(lp-b))))
            interval_width=float(np.median(np.exp(c-a+2*w)))
            lo,hi=spec["interval_coverage_bounds"]
            coverage.append(dict(n=int(v.sum()),factor=factor,coverage80=hit,interval_median_factor=interval_width,
                                 point_estimates_within_thresholds=bool(v.sum()>=spec["min_labeled_per_resolved_spin_output"] and
                                 lo<=hit<=hi and factor<=spec["max_spin_median_factor"] and interval_width<=spec["max_median_interval_factor"])))
        v=selected&db["mass_ok"].numpy();mae=np.abs(m[v]-db["m"][v].numpy()).mean(0)
        u=selected&db["fe_ok"].numpy();iron=np.abs(f[u]-db["fe"][u].numpy()).mean(0)
        seen.append(dict(suite=cohort,mass_n=int(v.sum()),iron_n=int(u.sum()),mass_mae=mae.tolist(),iron_mae=iron.tolist(),
                         spin_periods=coverage))
    return dict(passed=False,status="rotation periods scored; no measured spin poles in source tables",
                independent_collision_count=len(rows),required_pole_count=spec["spin_pole_labels_required"],
                pole_count=0,comparison=seen)


def evaluate_release(bundle,previous=None,role="test",sph_tables=None):
    rules,recipe=verified_exam()
    definition=json.loads(bundle.read_text())
    for k in definition["components"]:weight(bundle,k)
    exam=json.loads((RESULT/"solar-benchmark-v1/de440s.json").read_text())
    tests={k:dict(passed=False,status="candidate-specific scored evidence missing") for k in rules["tests"]}
    tests["siblings"]=siblings(bundle,previous,rules,recipe,role)
    tests["mass_scaling"]=scaling(bundle,exam,rules)
    if "rotating_impact" in definition["components"]:
        tests["spin_material"]=spin_material(bundle,rules,sph_tables)
    if "secular_step" not in definition["components"]:
        tests["solar_ephemeris"]=dict(passed=False,scored_planets=0,required_planets=8,
            status="candidate has no whole-system orbital state output; direct reference is excluded")
        tests["secular"]=dict(passed=False,scored_families=0,status="no learned orbital propagator")
    else:
        from secular_exam import ephemeris,suite
        tests["solar_ephemeris"]=ephemeris(bundle,exam,rules["tests"]["solar_ephemeris"])
        tests["secular"]=suite(bundle,exam,rules["tests"]["secular"])
    return dict(version=definition["version"],bundle_sha256=sha(bundle),previous_sha256=sha(previous) if previous else None,
                exam_seal_sha256=SEALED,gate_spec_sha256=sha(CONFIG/"gates.json"),exam_role=role,tests=tests,
                promoted=all(r["passed"] for r in tests.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("bundle",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--previous",type=Path);p.add_argument("--role",choices=("test","confirm"),default="test")
    p.add_argument("--sph-tables",type=Path);a=p.parse_args()
    torch.set_num_threads(1);result=evaluate_release(a.bundle,a.previous,a.role,a.sph_tables)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(dict(promoted=result["promoted"],failed=[k for k,v in result["tests"].items() if not v["passed"]])))
    raise SystemExit(0 if result["promoted"] else 2)
