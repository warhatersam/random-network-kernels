# Random network kernels

Numerical experiments on randomly initialized, fully connected ReLU networks. For each case, I sampled 1,000 networks with the inputs fixed and averaged the preactivation statistics over the ensemble.

## Kernel as a function of depth

![Diagonal kernel with ordinary and critical initialization](figures/kernel-by-depth.png)

Fit the kernel to the form

$$K^{(\ell)}=A e^{\kappa(\ell-1)}+K_0.$$

The χ² fit accounts for correlations between layers. Its interpretation is approximate because the covariance is estimated from the sample and the fit is nonlinear.

With ordinary initialization, the diagonal kernel decreases toward 0.489. With critical initialization it stays approximately constant (1.003 at layer 1 and 0.987 at layer 20 at width 100).

## Connected fourth moment

![Normalized connected fourth moment for widths 100, 200 and 400](figures/fourth-moment-by-width.png)

For critical initialization, repeat the calculation at widths 100, 200 and 400. The fourth moment is averaged before calculating V. The dashed lines represent the leading-order prediction, 5(ℓ−1)/width.

The normalized connected fourth moment at layer 20 is 1.505, 0.539 and 0.265 respectively. The deviation from Gaussian statistics decreases as the width increases. The theoretical approximation works better for wider networks at this depth.

## Code

Run [kernels.ipynb](kernels.ipynb) in Colab or Jupyter after installing `requirements.txt`. No dataset is needed. The original local script, `run_init.py`, defaults to a larger experiment. The plots above were regenerated from the notebook.

PHY359, University of Toronto.
