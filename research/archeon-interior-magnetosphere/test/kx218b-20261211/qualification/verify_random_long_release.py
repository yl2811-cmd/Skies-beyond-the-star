"""Bind the random-spacing ensemble's two long horizons to three independent whole-birth confirmations."""
import argparse
import hashlib
import json
from pathlib import Path
from random_long_release_exam import ROOT,REF,RULE,PARENT,LATE,SPEC


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(out):
    out=out.resolve()
    folder=ROOT/'results/random-long-release-exam'
    reports=[folder/(k+'.json') for k in ('original','paired_random','prospective')]
    files=[PARENT,LATE,SPEC,RULE]
    source=ROOT/'results/field-and-compact-v25/extended-transfer-confirmation.json'
    contrast=json.loads(source.read_text())['scores']
    if not all(contrast['random_spacings_'+str(t)]['passed'] and not contrast['smooth_challenge_'+str(t)]['passed'] for t in (1024,4096)):
        raise ValueError('reconcile observed transfer scope before release')
    examples=[]
    for p in reports:
        q=json.loads(p.read_text())
        if q['parent_sha256']!=sha(PARENT) or q['late_sha256']!=sha(LATE) or q['design_sha256']!=sha(RULE) or q['cohort']!=p.stem:
            raise ValueError('stale long-clock report')
        if set(q['score'])!={'1024','4096'} or not all(v['passed'] and not v['issues'] for v in q['score'].values()):
            raise ValueError('unqualified horizon in '+p.stem)
        if q['outside_real_system']['status']!='outside_registered_random_spacing_ensemble':raise ValueError('unprotected scope')
        examples.append(q['first_example'])
    src=['ml_fork/'+s+'.py' for s in ('random_long_ensemble','compact_whole_clock','system_forecast','system_clock','system_inputs','deep_clock')]
    src+=['qualification/'+s+'.py' for s in ('compact_whole_reference','system_reference','orbit_pilot')]
    train=['qualification/'+s+'.py' for s in ('compact_long_exam','compact_whole_continuation','long_clock_release_reference','random_long_release_exam','verify_random_long_release','registered_named_dynamics','compact_clock_calibration','system_examples')]
    train+=['ml_fork/'+s+'.py' for s in ('train_compact_whole','train_system_clock','checkpoint_archive')]
    files+=reports+[source,REF/'long-train.jsonl']+[ROOT/s for s in src+train]
    out.mkdir(parents=True,exist_ok=True);p=out/'examples.json';p.write_text(json.dumps(examples,indent=2)+'\n');files.append(p)
    r=dict(accepted=True,scope='Seeded independent-spacing 32+2 Newtonian generator alone, at 1024 and 4096 inner periods; observation is the first period',
        negative_control='Both smooth-spacing horizons failed. Neither arbitrary caller-supplied systems nor Archeon qualify.',
        runtime_sources=src,files={str(p.relative_to(ROOT)):sha(p) for p in files},restore_entry='ml_fork/random_long_ensemble.py')
    (out/'qualification.json').write_text(json.dumps(r,indent=2)+'\n');print(len(files))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);a=p.parse_args();verify(a.out)
