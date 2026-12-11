# KX218B independent-spacing long clock 0.38.0

This Newtonian clock covers 32 inner bodies and two outer giants generated
from the registered independent-spacing birth prior. It estimates cumulative
risk of the first Hill encounter or earlier physical contact at 1,024 and
4,096 inner periods, given a one-period observation. The public predictor
accepts only the registered prior and a 32-bit unsigned seed. The acceptance
applies to that generator. Both horizons failed the separate smooth-spacing
challenge. The registered Archeon system and caller-supplied systems are
outside the qualification.

From the repository root, use the existing SKBS Python 3.11 environment
with NumPy, SciPy, PyTorch, REBOUND and SPOCK:

```sh
cd research/archeon-interior-magnetosphere/test/kx218b-20261211
launcher="$HOME/Library/Application Support/SKBS/KX218B-spock-20261211/run.sh"
for seed in 1941000 2041000 3371000; do
  "$launcher" -B ml_fork/random_long_ensemble.py \
    results/compact-calibrated/calibrated-compact-system.pt \
    results/field-and-compact-v25/long-system-clock.json \
    qualification/benchmark_v2/compact-whole-system.json "$seed"
done
```

Compare each JSON object with the matching entry in `examples.json`.
`qualification.json` lists SHA-256 digests of the 30 frozen files,
including the parent, continuation coefficients, training provenance and
all three score reports. The three reports record 192 original, 256
paired-random and 512 prospective birth draws. The backup contains the
frozen score reports and small replay, with training and examination
sources for provenance. Refitting or rescoring the full cohorts requires
their original reference and feature files.
