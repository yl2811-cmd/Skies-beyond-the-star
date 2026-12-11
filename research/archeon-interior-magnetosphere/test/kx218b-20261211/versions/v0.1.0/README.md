# KX218B v0.1.0 · First Hill-encounter fine-tune

This checkpoint pairs with the KX218B orbit-pilot source snapshot in commit `6dff643162297bc569568409b7d2fa0ac7248424`. The checkpoint contains the selected model and optimizer state. [Checkpoint bytes](../../results/orbit-pilot-v1/hill.pt) · [Evaluation summary](../../results/orbit-pilot-v1/hill-training.json) · [Stage record](../../results/orbit-pilot-v1/stage.json) · [Reproduction and scientific scope](../../ORBIT-PILOT.md)

The SHA-256 of `hill.pt` is `5b3c79d14e3e1cbaa6b229dd9c63b1f32eaab5e446a93246794123e126ec2ad4`.

The model estimates first inward mutual-Hill encounter, conditioned on survival through the first inner orbit. Evaluation used synthetic trios and included 372 held-out systems with 83 encounters. The paired Brier intervals span zero for both the frozen and scratch comparisons. This test leaves long-horizon and whole-disc KX218 use unqualified.

For the upstream initialization and its licensing and credits, see [v0.0.0](../v0.0.0/README.md). To run the synthetic example from the experiment root, use `python -B ml_fork/predict_hill.py qualification/example-trio.json results/orbit-pilot-v1/hill.pt`.
