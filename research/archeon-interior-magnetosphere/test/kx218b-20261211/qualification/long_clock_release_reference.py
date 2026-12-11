"""Independently resolve 512 new preregistered random-spacing systems to 4096P."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib,json
from pathlib import Path
from compact_whole_reference import opening,SPEC
from system_reference import generate_record
from compact_whole_continuation import one
RULE=SPEC.parent/'random-long-clock-release.json'


def record(job):
    seed,config=job
    short=generate_record(opening(seed,config,'random_spacings'),256)
    late=one((short,(1024,4096)))
    short.update(role='prospective_long_random',sampling_family='random_spacings',late_reference=late,
                 prospective_design_sha256=hashlib.sha256(RULE.read_bytes()).hexdigest())
    return short


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    spec=json.loads(SPEC.read_text());rule=json.loads(RULE.read_text());first=rule['prospective']['first_seed'];n=rule['prospective']['count'];todo=set(range(first,first+n))
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(exist_ok=True,parents=True);tmp=a.output.with_suffix('.partial')
    if tmp.exists():
        for row in map(json.loads,tmp.open()):
            if row['prospective_design_sha256']!=hashlib.sha256(RULE.read_bytes()).hexdigest():raise ValueError('different prior')
            todo.remove(row['seed'])
    with tmp.open('a') as f,ProcessPoolExecutor(a.workers) as pool:
        for z in pool.map(record,[(seed,spec) for seed in sorted(todo)],chunksize=1):
            f.write(json.dumps(z,allow_nan=False,separators=(',',':'))+'\n');f.flush()
    tmp.replace(a.output)
