"""Require the frozen generator-only long clock to pass each whole cohort and both horizons."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'ml_fork'))
from random_long_ensemble import predictor
from compact_whole_reference import SPEC
RULE=SPEC.parent/'random-long-clock-release.json'
REF=ROOT/'results/compact-whole-reference'
PARENT=ROOT/'results/compact-calibrated/calibrated-compact-system.pt'
LATE=ROOT/'results/field-and-compact-v25/long-system-clock.json'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def get_rows(cohort):
    if cohort=='original':
        late={s['seed']:s for s in map(json.loads,(REF/'long-test.jsonl').open())}
        return [(r,late[r['seed']]) for r in map(json.loads,(REF/'test.jsonl').open()) if r['seed'] in late]
    if cohort=='paired_random':
        late={s['seed']:s for s in map(json.loads,(REF/'long-final-paired.jsonl').open()) if s['family']=='random_spacings'}
        return [(r,late[r['seed']]) for r in map(json.loads,(REF/'final-paired.jsonl').open()) if r['sampling_family']=='random_spacings' and r['seed'] in late]
    return [(r,r['late_reference']) for r in map(json.loads,(REF/'random-long-prospective.jsonl').open())]


def run(out,names):
    torch.set_num_threads(1);run_model=predictor(PARENT,LATE,SPEC);cfg=json.loads(RULE.read_text());g=cfg['gate']
    training=[z['late'] for z in map(json.loads,(REF/'long-train.jsonl').open()) if z['status']!='no_valid_context']
    baseline=[float(np.mean([r[j] for r in training if r[j] is not None])) for j in range(2)]
    for lab in names:
        records=get_rows(lab);seeds={r['seed'] for r,z in records}
        if len(seeds)!=len(records):raise ValueError('duplicate seed')
        rows=[]
        for r,gold in records:
            if r['records'].get('active',{}).get('known_any',[None])[0]!=0:continue
            p=run_model(dict(prior='independent_compact_32_plus_2',seed=r['seed']))
            rows.append(dict(seed=r['seed'],late=gold['late'],prediction=p))
        rg=np.random.default_rng(2183741);tail=.05/(2*g['multiple_comparisons']);scores={}
        for j,t in enumerate((1024,4096)):
            known=[z for z in rows if z['late'][j] is not None];served=[z for z in known if z['prediction']['status']=='conditional_long_random_spacing_clock']
            y=np.array([z['late'][j] for z in served]);v=np.array([z['prediction']['cumulative_risk'][j] for z in served]);old=np.array([z['prediction']['parent_256P_diagnostic'] for z in served])
            draw=rg.integers(len(y),size=(g['resamples'],len(y)))
            ci=lambda z:np.quantile(z[draw].mean(1),[tail,1-tail]).tolist()
            b=ci(v-y);cost=(v-y)**2;d=ci(cost-(y-baseline[j])**2);prior=ci(cost-(y-old)**2);issues=[]
            if len(y)<g['minimum_after_context'] or len(y)/max(1,len(known))<g['min_served_fraction']:issues.append('insufficient serving coverage')
            if len(known)/len(rows)<g['min_known_fraction']:issues.append('insufficient direct labels')
            if min(y.sum(),len(y)-y.sum())<g['minimum_events_and_survivors']:issues.append('event counts')
            if max(abs(np.array(b)))>g['max_abs_bias']:issues.append('calibration')
            if max(d[1],prior[1])>g['max_brier_regression']:issues.append('Brier regression')
            scores[str(t)]=dict(passed=not issues,issues=issues,n=len(y),events=int(y.sum()),brier=cost.mean(),bias_interval=b,
               vs_prevalence_interval=d,vs_256P_plateau_interval=prior,known=len(known),after_context=len(rows))
        out.mkdir(exist_ok=True,parents=True);resp=dict(cohort=lab,score=scores,draws=len(records),parent_sha256=sha(PARENT),late_sha256=sha(LATE),
            design_sha256=sha(RULE),outside_real_system=run_model(dict(prior='smooth_challenge',seed=0)),
            first_example=next(v['prediction'] for v in rows if v['prediction']['status']=='conditional_long_random_spacing_clock'))
        (out/(lab+'.json')).write_text(json.dumps(resp,indent=2,allow_nan=False)+'\n');print(lab,[(k,v['passed']) for k,v in scores.items()],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('cohorts',nargs='+',choices=('original','paired_random','prospective'))
    a=p.parse_args();run(a.out,a.cohorts)
