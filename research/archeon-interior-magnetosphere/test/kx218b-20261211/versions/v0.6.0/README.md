# KX218B v0.6.0 · Experimental rotating impacts

This archive adds the rotating iron-core and granite-mantle contact head and preserves the five components from v0.5.0 byte for byte. The scientific promotion gate failed. Measured remnant spin periods support the reported evaluation, and measured post-impact spin poles are unavailable. [Scientific scope](../../ROTATING-IMPACT.md) · [Gate output](../../results/rotating-impact-v6/release-gate.json) · [Bundle](../../results/rotating-impact-v6/bundle.json)

[Checkpoint](../../results/rotating-impact-v6/rotating.pt) SHA-256 `49ec7415ffd46d42ba3a50e4e921882bb1a10f2c54d3a52c114d8fd9347593d3`.

The source experiments are by Miles Timpe, Maria Han Veiga, Mischa Knabenhans, Joachim Stadel, and Stefano Marelli. [Paper](https://doi.org/10.1186/s40668-020-00034-6) · [Dryad data, CC0 1.0](https://doi.org/10.5061/dryad.j6q573n94) · [DataCite rights metadata](https://api.datacite.org/dois/10.5061/dryad.j6q573n94) · [ÆGIS repository GPL v3 license](https://github.com/mtimpe/aegis-emulator/blob/4d50603faa2f560d89a949f75fdc91cce0970129/LICENSE)

To obtain the CSV inputs for independent scoring, run the following in a temporary directory. The verifier checks the SHA-256 of each file.

```sh
source_url=https://raw.githubusercontent.com/mtimpe/aegis-emulator/4d50603faa2f560d89a949f75fdc91cce0970129/datasets
for file in 12D_LHS10K.csv 12D_LHS200.csv 12D_LHS500.csv; do
  curl --fail --location --output "$file" "$source_url/$file"
done
```

From the restored experiment directory and with the SPOCK environment active, run the versioned example:

```sh
python3 -B ml_fork/kx218b.py results/rotating-impact-v6/bundle.json results/rotating-impact-v6/example-request.json
```

[Training and holdout metrics](../../results/rotating-impact-v6/rotating-training.json) · [Stage receipt](../../results/rotating-impact-v6/stage.json) · [Original-column diagnostic](../../results/rotating-impact-v6/as_printed_column_scores.json)
