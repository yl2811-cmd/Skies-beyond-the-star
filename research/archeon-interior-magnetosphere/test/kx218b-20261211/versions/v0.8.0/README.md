# KX218B v0.8.0 · Experimental orbit propagation

This archive adds event-free eight-planet orbit propagation using Laplace–Lagrange theory and an optional learned frequency correction. The bundle pins the six inherited v0.7.0 components. The short Solar System position errors fail the scientific gate on the learned path. The direct IAS15 reference is scored independently. [Scientific results and scope](../../SECULAR-ORBITS.md) · [Bundle](../../results/secular-orbits-v8/bundle.json) · [Gate output](../../results/secular-orbits-v8/release-gate.json)

[Secular checkpoint](../../results/secular-orbits-v8/secular.npz) SHA-256 `a7bb1d45b9ce5f0dd5dc4f2b46dcde14602371b714c2d43dedd0457c31bc9bfa`. [Training scope and scores](../../results/secular-orbits-v8/secular-training.json) · [Stage receipt](../../results/secular-orbits-v8/stage.json)

Run the archived research example from the experiment directory with the SPOCK Python environment active.

```sh
bundle=results/secular-orbits-v8/bundle.json
example=results/secular-orbits-v8/example-request.json
python3 -B ml_fork/kx218b.py "$bundle" "$example"
python3 -B ml_fork/kx218b.py "$bundle" "$example" --production --decision results/secular-orbits-v8/release-gate.json
```

The second command is expected to reject this failed decision. Recalculation of the scientific gate also requires external N-body reference runs and the local native dust backend. The [dust control](../../qualification/dust_controls.py) accepts `--native PATH` to the solver directory containing `soup_f216.py` and `grow_f216.py`, with `psim_genesis.py` available on the native model path. The mass-scaling gate loads the solver from the default location in [the dust wrapper](../../field_fork/dust_field.py). The Python scripts and archived scores are here. The local native implementation and long-integration outputs stay with the SKBS environment.

[Independent v0.7.0 16P replication summary](../../results/system-clock-v7/replication-16P.json) · [Frozen replication recipe](../../qualification/benchmark_v1/sibling-replication.json)
