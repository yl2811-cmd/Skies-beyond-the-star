"""Extract a reproducible multi-epoch Solar System examination from JPL DE440s."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from jplephem.spk import SPK
import numpy as np


AU_KM = 149597870.7
JD0 = 2451545.0
YEAR = 365.25
IDS = (10, 1, 2, 3, 4, 5, 6, 7, 8, 399, 301)
NAMES = ("Sun", "Mercury", "Venus", "Earth-Moon", "Mars", "Jupiter", "Saturn",
         "Uranus", "Neptune", "Earth", "Moon")
ROOT_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/"


def freeze(kernel, constants, output):
    fingerprint = hashlib.md5(kernel.read_bytes()).hexdigest()
    if fingerprint != "3917ee56769db332790c751e2168843d":
        raise ValueError("DE440s differs from the NAIF checksum bulletin")
    gm = {int(idx): float(value.replace("D", "E")) for idx, value in
          re.findall(r"BODY(\d+)_GM\s*=\s*\(\s*([\d.Ee+D-]+)\s*\)", constants.read_text())}
    np.testing.assert_allclose(gm[399] + gm[301], gm[3], rtol=1e-14)
    eps = np.deg2rad(84381.448 / 3600)
    rotation = np.array([[1, 0, 0], [0, np.cos(eps), np.sin(eps)], [0, -np.sin(eps), np.cos(eps)]])
    grid = (-100, -25, -10, -5, -1, 0, 1, 5, 10, 25, 100)
    states = {}
    with SPK.open(str(kernel)) as spk:
        for year in grid:
            jd = JD0 + YEAR * year
            bodies = {}
            for idx in IDS:
                chain = [(0, 3), (3, idx)] if idx in (399, 301) else [(0, idx)]
                p, v = np.sum([spk[a, b].compute_and_differentiate(jd) for a, b in chain], axis=0)
                bodies[str(idx)] = np.r_[rotation @ p, rotation @ v].tolist()
            cmb = (gm[399]*np.array(bodies["399"]) + gm[301]*np.array(bodies["301"]))/gm[3]
            np.testing.assert_allclose(cmb, bodies["3"], atol=1e-4, rtol=1e-14)
            states[str(year)] = bodies
    data = dict(epoch_jd_tdb=JD0, years=grid, days_per_year=YEAR, au_km=AU_KM, ids=IDS,
                names=dict(zip(IDS, NAMES)), gm_km3_s2={i: gm[i] for i in IDS},
                origin="Solar System Barycenter", frame="ECLIPJ2000", geometric=True,
                position_unit="km", velocity_unit="km/day", states=states,
                sources=[ROOT_URL+"spk/planets/de440s.bsp", ROOT_URL+"pck/gm_de440.tpc"],
                md5_bulletin=ROOT_URL+"spk/planets/aa_checksums.txt", kernel_md5=fingerprint,
                kernel_sha256=hashlib.sha256(kernel.read_bytes()).hexdigest(),
                gm_sha256=hashlib.sha256(constants.read_bytes()).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kernel", "constants", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    freeze(args.kernel, args.constants, args.output)
