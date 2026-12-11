# KX218B v0.3.0 · Physical-contact material outcomes

The third version pairs the v0.2.0 DeepRegressor clock with a material head for physical contact between differentiated iron–silicate bodies. [Scientific scope and reproduction](../../CONTACT-MATERIAL.md) · [Bundle](../../results/contact-material-v3/bundle.json) · [Training and evaluation](../../results/contact-material-v3/material-training.json) · [Stage record](../../results/contact-material-v3/stage.json)

The material head uses first-contact SPH labels. On the 245 held-out systems, the largest-remnant, second-remnant, and total-debris mass MAEs were 1.64, 1.50, and 0.75 percentage points of total incoming mass. The applicability check combines bounds and neighborhood support. Its checkpoint embeds a subset of the published training coordinates for that check. Model scope follows the differentiated, initially non-rotating bodies in the source study. Predictions of individual fragment sizes and second-remnant binding near zero energy remain unresolved.

Training coordinates and labels are from Emsenhuber, Asphaug, Cambioni, Gabriel, Schwartz, Melikyan, and Denton (2024), *A New Database of Giant Impacts over a Wide Range of Masses and with Material Strength: A First Analysis of Outcomes*, PSJ 5, 59, Table 2, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Publisher article, Table 2 and license](https://doi.org/10.3847/PSJ/ad2178)

[Material checkpoint](../../results/contact-material-v3/material.pt) SHA-256 `6e1859a6d8185324c502cd97f1388fa598f3b18c14853b510d4c33c0f0c1f28f`.

[Inherited clock checkpoint](../../results/long-clock-v2/deep-clock.pt) SHA-256 `776445f5f0ada89d68381c94656e3f416589ee2925a80b6b9306b01bf9e4d28d`.
