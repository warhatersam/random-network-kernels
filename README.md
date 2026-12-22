# Random network kernels

I sampled ensembles of 1,000 randomly initialized ReLU networks to see how preactivation statistics change with depth. The inputs stay fixed; only the weights and biases are redrawn.

## What changed with depth

At ordinary initialization the diagonal kernel fell toward 0.489. At critical initialization it stayed roughly flat: 1.003 at layer 1 and 0.987 at layer 20 for width 100.

![Diagonal kernel by depth for ordinary and critical initialization, on the same vertical scale.](figures/kernel-by-depth.png)

Wider networks stayed closer to Gaussian. At layer 20 the normalized connected fourth moment was 1.505, 0.539, and 0.265 at widths 100, 200, and 400. The dashed curves show the leading-order prediction, which assumes depth is small relative to width. The width-100 curve pulls away most at greater depth.

![Normalized connected fourth moment by layer for three widths, with leading-order predictions as dashed lines.](figures/fourth-moment-by-width.png)

## Run it

Install with `pip install -r requirements.txt`, then run `kernels.ipynb` in Colab or Jupyter. No dataset is needed. The separate `run_init.py` script defaults to a much larger experiment.

Based on PHY359 coursework at U of T.
