"""Extract factual q, v-infinity, orientation and largest remnant columns from Richardson et al. Table I."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from pypdf import PdfReader


def extract(path):
    text=PdfReader(path).pages[18].extract_text(extraction_mode="layout")
    if "TABLE I" not in text or "Elongated Progenitor Encountering Earth" not in text:
        raise ValueError("expected printed page 65, Table I")
    rows=[]
    for line in text.splitlines():
        parts=line.split()
        if len(parts)<7 or not re.fullmatch(r"[1-3]\.\d",parts[0]): continue
        if parts[3] not in ("N","M","B","S"):raise ValueError("unexpected disruption category")
        masses=[float(line[i:j].strip() or 0.) for i,j in ((100,122),(122,144),(144,165),(165,187))]
        if masses[0]!=float(parts[6]) or abs(sum(masses)-1)>.0021:
            raise ValueError("invalid table mass columns")
        rows.append(dict(q_earth_radii=float(parts[0]),vinf_kms=int(parts[1]),orientation_deg=int(parts[2]),
                         category=parts[3],mrem=masses[0],macc=masses[1],morb=masses[2],mesc=masses[3]))
    if len(rows)!=len({(r["q_earth_radii"],r["vinf_kms"]) for r in rows}) or len(rows)!=64:
        raise ValueError("incomplete table")
    lookup={(r["q_earth_radii"],r["vinf_kms"]):r for r in rows}
    # Independent readings from the rendered page, covering a stripping case and an intact case.
    for q,v,f in ((1.,3,.105),(1.4,6,.251),(1.8,9,.696),(2.2,9,.939),(2.6,3,.798),(3.8,24,1.)):
        if lookup[q,v]["mrem"]!=f:raise ValueError("transcribed table differs from rendered source")
    return dict(source="Richardson, Bottke & Love 1998, Icarus 134:47-76, Table I p.65",
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                physical_scope=dict(host="Earth",progenitor="elongated rubble pile",spin_period_h=6,
                                    density_kg_m3=2000,axes_km=[2.8,1.7,1.5],
                                    orientation="table-specific orientation at perigee, prograde; not isotropically averaged"),
                rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("pdf",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(extract(a.pdf),indent=2)+"\n")
