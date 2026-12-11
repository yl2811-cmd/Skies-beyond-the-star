# KX218B solar audit milestone

This milestone audits the existing orbit-clock, material and flyby releases and includes a direct-integration solar reference. Model versions and checkpoint bytes follow the preceding release. [Audit results and limits](../../FOUR-RELEASE-AUDIT.md) · [Solar System benchmark plan](../../SOLAR-SYSTEM-BENCHMARK.md) · [Machine-readable results](../../results/solar-benchmark-v1/four-releases.json)

Run commands from the experiment directory in a separate checkout of this tag. The local audit used SPOCK 2.1.1, REBOUND 4.6.0, REBOUNDx 4.6.2, NumPy 2.4.6, SciPy 1.17.1 and PyTorch 2.15.0. The package archive is included under `versions/v0.0.0`. Install `jplephem` to rebuild the epoch and comparison vectors from the JPL files.

```sh
export PYTHONHASHSEED=0
python=python3
clock=results/extended-clock-reference
flyby=results/flyby-reference-v1
solar=results/solar-benchmark-v1
mkdir -p "$clock" "$flyby" "$solar"

"$python" -B qualification/long_labels.py "$clock/four-version-blind-1024.jsonl" --start 4420 --count 128 --horizon 1024 --families original giant_rock giant_giant asteroid_planet
"$python" -B qualification/long_labels.py "$clock/four-version-wide-blind-1024.jsonl" --start 4420 --count 128 --horizon 1024 --families distant_giant
"$python" -B qualification/orbit_pilot.py "$flyby/version-audit-nbody.jsonl" --start 6900 --per-family 320 --periods 16 --precision standard
"$python" -B qualification/flyby_geometry.py "$flyby/version-audit-passages.jsonl" "$flyby/version-audit-nbody.jsonl"
"$python" -B qualification/solar_replay.py "$solar/de440s.json" "$solar/short-ephemeris-replayed.json"
```

The combined four-release audit also uses `results/orbit-pilot-v1/psjad2178t2_mrt.txt` from [Emsenhuber et al., 2024, Table 2, CC BY 4.0](https://doi.org/10.3847/PSJ/ad2178). Place the original local versions of `natural-passages.jsonl` and `fresh-passages.jsonl` in `results/flyby-reference-v1`. The code checks the audit IDs against these two archived training cohorts before scoring. [v0.1.0 baseline](https://github.com/yl2811-cmd/Skies-beyond-the-star/tree/kx218b-v0.1.0) · [v0.2.0 baseline](https://github.com/yl2811-cmd/Skies-beyond-the-star/tree/kx218b-v0.2.0)

```sh
"$python" -B qualification/four_release_audit.py "$solar/four-releases-replayed.json"
```

To rebuild the frozen ephemeris, obtain `de440s.bsp` and `gm_de440.tpc` from the exact NASA NAIF URLs in the [ephemeris receipt](../../results/solar-benchmark-v1/de440s.json). The JPL kernel and constants checksums are recorded there. Run `python3 -B qualification/solar_ephemeris.py de440s.bsp gm_de440.tpc results/solar-benchmark-v1/de440s-rebuilt.json`. The direct reference integrations and audit diagnostics may embed timings, so compare numerical results independently of timeline metadata.

## SHA-256

```text
84f7f75faece49432c0ee30e6a15db464555ac95156f64419c6e34fa6b3b57d5  FOUR-RELEASE-AUDIT.md
644d3c6a9bb1e7f919bc94051776396e23be9e203ee6b720981add33a3ccb29f  SOLAR-SYSTEM-BENCHMARK.md
8ea3a98ba0cd96f8be9c4903ee5e51a43114124cbbb0e7b1c66a134fcf4a9e3e  qualification/solar_ephemeris.py
8b5ea84b2b98e8626bbaa1967cda0e81849a0387308e3f8b0fbbca4c6a0c0d64  qualification/solar_replay.py
07c2f31427bb4b4953ff806d89fd16471a22c3066e0e0a929d207908c1b78647  qualification/solar_secular.py
6aace4730dca69b92d43e00013f2c57df5bd55e9f69c7edb2801ec58097b1a30  qualification/four_release_audit.py
ef14e1dde6212be51fefce0fc407c12df113e9c46be7511ed055279e6ca135ce  qualification/long_labels.py
4377149a7c89a36c8911a61344b0abaccd059104815750d65d0d89c6a6fc2545  results/solar-benchmark-v1/four-releases.json
a8a025f6306cc5a6d5e6ea609db289c953e8b2ad06ea144bd32778e6e90b84fc  results/solar-benchmark-v1/short-ephemeris.json
9cbbc4bc922b41d0e4a8735d140e455a6c69de882cc78cd7078f67e3da0f3413  results/solar-benchmark-v1/de440s.json
```
