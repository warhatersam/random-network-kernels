# Random network kernels

I sampled randomly initialized ReLU networks to study how preactivation correlations change with depth. The experiments compare ordinary and critical initialization, fit the kernel's depth dependence, and examine the normalized connected fourth moment at different widths.

The dashed comparison in the fourth-moment plots is the leading-order prediction, 5(layer - 1)/width.

```sh
pip install -r requirements.txt
```

Run `kernels.ipynb` in Colab or Jupyter. It compares widths 100, 200 and 400. The original ensemble script is `run_init.py` (its default experiment is much larger).

Based on PHY359 coursework at U of T.
