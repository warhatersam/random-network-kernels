# Random network kernels

For an ensemble of M networks, estimate the kernel at layer ℓ from preactivations with the same two inputs fed through a large number of randomly initialized ReLU networks (1,000 in this case):

$$K_{\alpha\beta}^{(\ell)}\approx\frac{1}{Mn_\ell}\sum_{r=1}^{M}\sum_{i=1}^{n_\ell}z_{\alpha i}^{(\ell,r)}z_{\beta i}^{(\ell,r)}.$$

The diagonal entries use squared preactivations. Networks have 20 layers; the ensemble is resampled for different weight and bias initialization constants.

## Kernel evolution with depth

I fitted the kernel plots with an exponential model,

$$K^{(\ell)}=Ae^{\kappa(\ell-1)}+K_0.$$

| C_W = 0.4025, C_b = 0.0160 | C_W = 0.9716, C_b = 0.7714 |
| --- | --- |
| ![Kernel evolution and exponential fits](figures/submitted-kernel-a2.png) | ![Kernel evolution and exponential fits](figures/submitted-kernel-a3.png) |

In the first case, the diagonal kernels have κ = −1.598 and −1.623, with reduced χ² = 1.22 and 1.19 respectively. The off-diagonal kernel gives κ = −3.932 and reduced χ² = 11.13, indicating a poorer exponential fit. All three approach K₀ ≈ 0.020.

In the second case, κ = −0.729, −0.694 and −0.765, with reduced χ² = 0.643, 0.657 and 0.643. All three approach K₀ ≈ 1.495.

## Critical initialization

For C_W = 2 and C_b = 0, the diagonal entries K_aa and K_bb are approximately independent of layer number.

![Kernel evolution at critical initialization](figures/submitted-kernel-critical.png)

## Connected fourth moment

For zero-mean preactivations, the connected fourth moment with all indices equal is

$$\mathbb E[z_i^4]-3\big(\mathbb E[z_i^2]\big)^2.$$

Define F = E[z_i⁴] and K = E[z_i²]. Neglecting the subleading correction,

$$\frac{V^{(\ell)}}{(K^{(\ell)})^2}\approx\frac{F^{(\ell)}}{3(K^{(\ell)})^2}-1.$$

F and K can be calculated the same way as above, by averaging over many networks.

| n = 100 | n = 200 | n = 1000 |
| --- | --- | --- |
| ![Measured fourth moment at n=100](figures/submitted-fourth-moment-100.png) | ![Measured fourth moment at n=200](figures/submitted-fourth-moment-200.png) | ![Measured fourth moment at n=1000](figures/submitted-fourth-moment-1000.png) |

As n ≫ ℓ, the measured quantity approaches the leading-order prediction 5(ℓ−1)/n.

The figures above are from my homework submission. In the [local notebook](kernels.ipynb), the width comparison is 100, 200 and 400 instead of 1,000. [Rerun kernel plot](figures/kernel-by-depth.png) and [rerun fourth-moment plot](figures/fourth-moment-by-width.png).

## Code

Install `requirements.txt` and run `kernels.ipynb` in Colab or Jupyter. No dataset is needed. The separate `run_init.py` script defaults to a larger experiment.

PHY359, University of Toronto.
