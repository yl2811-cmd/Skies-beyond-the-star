# KX218B v0.5.0 · Experimental whole-system first-event clock

This tag preserves the fifth-round experiment for rollback and comparisons. The scientific promotion gate failed. The released-model history and the prior bundle remain available from [v0.4.0](https://github.com/yl2811-cmd/Skies-beyond-the-star/tree/kx218b-v0.4.0).

The model takes one inner orbit of context and forecasts a system's first named Hill encounter or earlier physical contact through 1,024 inner periods. All 383 eligible sibling systems were outside validated support, and the model produced orbital time series for zero of the eight Solar System planets. [Scientific summary](../../SYSTEM-CLOCK.md) · [Gate output](../../results/system-clock-v5/release-gate.json) · [Benchmark rules](../../qualification/benchmark_v1/gates.json) · [Benchmark plan](../../SOLAR-SYSTEM-BENCHMARK.md) · [Training plan](../../SPOCK-TRAINING-PLAN.md)

[System clock checkpoint](../../results/system-clock-v5/system-clock.pt) SHA-256 `6c2c0d1f6e532aa2e4098fa2a35ee0977d64d6ed6c89aab84283c75b8bbdf881`.

[Benchmark seal](../../results/benchmark-births-v1/seal.json) SHA-256 `7e2260bb87c29ebcd8ff77583a0d575adba1dd9a8fd1807b5cbb1b170dacec19`.

To restore and run the archived experimental example, use an isolated checkout of this tag and run from the experiment directory:

```sh
python3 -B ml_fork/kx218b.py results/system-clock-v5/bundle.json results/system-clock-v5/example-request.json
```

The [bundle](../../results/system-clock-v5/bundle.json) pins all inherited checkpoints and fitted coefficients. The [holdout verifier](../../qualification/verify_system_clock.py) checks experimental prediction replay.
