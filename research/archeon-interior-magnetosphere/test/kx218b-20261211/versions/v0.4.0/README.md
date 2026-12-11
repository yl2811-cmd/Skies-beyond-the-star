# KX218B v0.4.0 · Relative flyby and rubble-pile calibration

The flyby head predicts a left-censored periapsis distribution conditioned on the incoming relative state at the mutual Hill boundary. The sampled outcome is contact or an exterior periapsis. The bundle retains the v0.2.0 encounter clock and v0.3.0 contact-material model. [Scientific scope and reproduction](../../RELATIVE-FLYBY.md) · [Bundle](../../results/relative-flyby-v4/bundle.json) · [Evaluation](../../results/relative-flyby-v4/flyby-training.json) · [Stage record](../../results/relative-flyby-v4/stage.json)

The independent tidal calibration summarizes Richardson, Bottke, and Love (1998), Icarus 134, 47–76, Table I. Its fit applies to the specified elongated, cohesionless rubble pile encountering Earth. The giant-planet mapping tests dynamical similarity, and differentiated rocky-planet mass loss remains uncalibrated. [Publisher source](https://doi.org/10.1006/icar.1998.5954)

[Flyby checkpoint](../../results/relative-flyby-v4/flyby.pt) SHA-256 `0c423d8c6424fde71b57d8ba515ab7c31110e93f90c3da2d510b1e40936ac93d`.

[Rubble-pile fitted coefficients and calibration summary](../../results/relative-flyby-v4/rubble-calibration.json) SHA-256 `149e212df9eb911bfb040da1bc8e4b6ddc2d985bd1a0b31db187f89836fcabdd`. Both inherited weights are linked and pinned by the bundle.
