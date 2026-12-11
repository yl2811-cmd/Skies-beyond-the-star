# KX218B v0.9.0 · Experimental early conjunction clock

This archive adds a learned osculating-conjunction correction for the first 4 and 16 inner periods. The public entry caps both probabilities at the inherited 64P cumulative risk. The seven other bundle components retain their v0.8.0 weights.

On the independent 16P confirmation, Brier decreased from 0.02006 in v0.8.0 to 0.01228. Against the constant-frequency baseline the paired difference had upper bound −0.00493, short of the predetermined −0.005 threshold. This tag is an experiment and the scientific gate remains closed. [Scientific scope](../../CONJUNCTION-CLOCK.md) · [Stage receipt](../../results/early-clock-v9/stage.json) · [Initial gate](../../results/early-clock-v9/release-gate.json) · [Confirmation gate](../../results/early-clock-v9/confirm-gate.json)

[Checkpoint](../../results/early-clock-v9/conjunction.pt) SHA-256 `c7126c9ea1f0216cbbaf2cc2eaf2e4c0d75df539610ec5fae08925e6cc9cd12e`. [Bundle](../../results/early-clock-v9/bundle.json) · [Training receipt](../../results/early-clock-v9/conjunction-training.json) · [Frozen population specification](../../qualification/benchmark_v1/early-clock-training.json)

Run this from the experiment directory with the SPOCK Python environment active:

```sh
python3 -B ml_fork/kx218b.py results/early-clock-v9/bundle.json results/early-clock-v9/example-request.json
```

The large simulation and training inputs stay with the local experiment.
