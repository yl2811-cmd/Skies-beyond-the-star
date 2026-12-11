# KX218B v0.7.0 · Experimental Solar System sibling clock

The updated system clock warm-starts from the v0.5.0 whole-system checkpoint. This bundle retains the v0.6.0 versions of the other five components. The scientific promotion gate remains closed. The blind test contains 128 birth families. The 256P and 1,024P windows passed their individual gates. At 16P only 6 positive families reached scoring, below the minimum of 20, and the evidence for gain over the constant baseline remains insufficient. All 33 mass-scaling pairs passed the point-mass scale check. [Scientific scope](../../SIBLING-CLOCK.md) · [Gate output](../../results/system-clock-v7/release-gate.json)

[System clock checkpoint](../../results/system-clock-v7/system-clock.pt) SHA-256 `17fa2adf916666f2d71b71f32600521c7b67fe65098d13aef576fc6ec52933be`. [Bundle](../../results/system-clock-v7/bundle.json) · [Stage receipt](../../results/system-clock-v7/stage.json) · [Training input hashes and scores](../../results/system-clock-v7/system-training.json)

The [sealed recipe](../../qualification/benchmark_v1/siblings.json) defines the separate fit, validation and blind-test seed sets. [Source generator](../../qualification/solar_siblings.py) · [Feature preparation](../../qualification/system_examples.py) · [Training](../../ml_fork/train_system_clock.py)

From a fresh experiment directory with the SPOCK Python environment active, generate the sibling runs and prepare the two fitting inputs:

```sh
siblings=results/sibling-benchmark-v1
mkdir -p "$siblings"
for role in train validation test; do
  python3 -B qualification/solar_siblings.py "$siblings/$role.jsonl" --role "$role"
done
parent=results/long-clock-v2/deep-clock.pt
for role in train validation; do
  python3 -B qualification/system_examples.py "$siblings/$role.jsonl" "$siblings/$role.npz" "$parent"
done
```

The five v0.5.0 feature batches listed in the training receipt are also needed for exact training replay. Keep those files in their original local archive, pass them in the recorded order, and append the newly generated train and validation NPZ files in that order. The trainer uses `--warm-start results/system-clock-v5/system-clock.pt` with the deep-clock checkpoint as its parent. The generated test JSONL is reserved for scoring.

The archived checkpoint can run its example without recalculating the training or blind-test cohorts:

```sh
python3 -B ml_fork/kx218b.py results/system-clock-v7/bundle.json results/system-clock-v7/example-request.json
```
