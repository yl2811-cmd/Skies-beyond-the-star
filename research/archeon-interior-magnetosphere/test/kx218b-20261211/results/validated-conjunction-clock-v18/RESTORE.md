# KX218B sibling-system instability clock 0.18.0

This release covers the unforced eight-body sibling system (four inner rocky
bodies and four outer giants, no statistical field). The frozen independent
exams passed for 2,048 newly drawn families at 16 inner periods and another
1,024 families at 16, 256 and 1,024 inner periods. The qualification receipt
records the examination specs, metrics, report hashes and scope. The
manifests resolve each artifact relative to their own directory.

From the repository root, run the saved example using the existing SKBS
Python 3.11 environment with NumPy, SciPy, PyTorch, REBOUND, SPOCK and Numba:

```sh
project=research/archeon-interior-magnetosphere/test/kx218b-20261211
release="$project/results/validated-conjunction-clock-v18"
launcher="$HOME/Library/Application Support/SKBS/KX218B-spock-20261211/run.sh"
"$launcher" -B "$project/ml_fork/whole_clock.py" "$release/bundle.json" "$release/example-system.json"
```

Compare the returned edges, probabilities, early method and composition with
`example-result.json`. The loader checks all three component SHA-256 hashes.
The system-clock-v7 artifact and matching source dependencies are inherited
from the parent backup. This milestone qualifies the instability clock.
