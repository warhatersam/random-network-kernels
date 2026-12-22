

import network6_normal_init as network
import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit







rng = np.random.default_rng()
# C_W = rng.uniform(0, 1)
# C_b = rng.uniform(0, 1)
C_W = 2
C_b = 0


def exponential_fit(layer, amplitude, kappa, plateau):
    # Shift by one so amplitude is the deviation from the plateau at layer 1.
    return amplitude * np.exp(kappa * (layer - 1)) + plateau



if __name__ == "__main__":

    num_network = 1000
    network_shape = [2] + [2000] * 19 + [100]
    sum_Kab = np.zeros(len(network_shape) - 1)
    sum_Kaa = np.zeros(len(network_shape) - 1)
    sum_Kbb = np.zeros(len(network_shape) - 1)
    sum_fourth_moment = np.zeros(len(network_shape) - 1)
    # Keep each network's layer measurements to estimate uncertainty of the mean.
    # Last index: 0 = aa, 1 = bb, 2 = ab.
    kernel_samples = np.empty((num_network, len(network_shape) - 1, 3))
    x1 = np.random.randn(2, 1)
    x2 = np.random.randn(2, 1)
    x1 = x1 / np.linalg.norm(x1)
    x2 = x2 / np.linalg.norm(x2)
    for i in range(num_network):
        net = network.Network(network_shape, C_W, C_b)
        # get list of z of each layer
        z1_list = net.feedforward(x1)
        z2_list = net.feedforward(x2)
        for j in range(len(network_shape) - 1):
            kernel_samples[i, j] = [np.mean(z1_list[j] ** 2),
                                     np.mean(z2_list[j] ** 2),
                                     np.mean(z1_list[j] * z2_list[j])]
            sum_Kab[j] += np.mean(z1_list[j] * z2_list[j])
            sum_Kaa[j] += np.mean(z1_list[j] ** 2)
            sum_Kbb[j] += np.mean(z2_list[j] ** 2)
            # Same neuron in all four factors; use input x1 for part (c).
            sum_fourth_moment[j] += np.mean(z1_list[j] ** 4)

        Kab = sum_Kab / num_network
        Kaa = sum_Kaa / num_network
        Kbb = sum_Kbb / num_network

    # Average over networks BEFORE squaring the second moment.
    fourth_moment = sum_fourth_moment / num_network
    V = (fourth_moment - 3 * Kaa ** 2) / 3
    dimensionless_V = V / Kaa ** 2

    layers = np.arange(1, len(network_shape))

    plt.plot(layers, Kaa, label="K aa")
    plt.plot(layers, Kbb, label="K bb")
    plt.plot(layers, Kab, label="K ab")
    plt.xlabel("Layer")
    plt.ylabel("Kernel")

    print("C_W =", C_W, "C_b =", C_b)

    # K_star = C_b / (1 - C_W / 2)
    # K_first = C_b + C_W / 2  # unit input, input dimension 2

    # K_theory = K_star + (K_first - K_star) * (C_W / 2) ** (layers - 1)

    # plt.plot(layers, K_theory, "--", label="Diagonal theory")

    # Part (a): fit the measured curves, including their nonzero plateau.
    # With 0 < C_W < 1, the diagonal decay rate is log(C_W / 2).

    if 0 < C_W < 1 and 0 < C_b < 1:
        fit_results = {}
        chi_square_results = {}
        for sample_index, (values, name, color) in enumerate([(Kaa, "K aa", "C0"),
                                    (Kbb, "K bb", "C1"),
                                    (Kab, "K ab", "C2")]):
            if num_network <= len(layers):
                raise ValueError("Use more networks than layers to estimate the layer covariance")
            # Covariance of the ensemble MEAN, including correlations across layers.
            mean_covariance = np.cov(kernel_samples[:, :, sample_index],
                                     rowvar=False, ddof=1) / num_network
            initial_plateau = max(float(np.mean(values[-5:])), 1e-12)
            initial_guess = [values[0] - initial_plateau,
                             np.log(C_W / 2), initial_plateau]
            try:
                parameters, covariance = curve_fit(
                    exponential_fit, layers, values, p0=initial_guess,
                    sigma=mean_covariance, absolute_sigma=True,
                    bounds=([-np.inf, -50, 0], [np.inf, 0, np.inf]),
                    maxfev=20000)
            except (RuntimeError, ValueError) as error:
                print(f"Could not fit {name}: {error}")
                continue
            fit_results[name] = parameters
            amplitude, kappa, plateau = parameters
            residual = values - exponential_fit(layers, *parameters)
            chi_square = float(residual @ np.linalg.solve(mean_covariance, residual))
            degrees_of_freedom = len(layers) - len(parameters)
            reduced_chi_square = chi_square / degrees_of_freedom
            chi_square_results[name] = {
                "chi_square": chi_square,
                "degrees_of_freedom": degrees_of_freedom,
                "reduced_chi_square": reduced_chi_square,
            }
            dense_layers = np.linspace(layers[0], layers[-1], 300)
            plt.plot(dense_layers, exponential_fit(dense_layers, *parameters),
                     "--", color=color,
                     label=f"{name} fit (reduced chi2={reduced_chi_square:.2f})")
            print(f"{name}: A={amplitude:.6g}, kappa={kappa:.6g}, K0={plateau:.6g}")
            print(f"  chi2={chi_square:.6g}, dof={degrees_of_freedom}, "
                  f"reduced chi2={reduced_chi_square:.6g}")
        print("Fit model: A * exp(kappa * (layer - 1)) + K0")
    plt.legend()

    plt.figure()
    plt.plot(layers, dimensionless_V, label="Measured V / Kaa^2")
    width = network_shape[1]
    plt.plot(layers, 5 * (layers - 1) / width, "--",
             label="Leading-order theory: 5(layer - 1) / n")
    plt.xlabel("Layer")
    plt.ylabel("V / Kaa^2")
    plt.legend()
    plt.show()












