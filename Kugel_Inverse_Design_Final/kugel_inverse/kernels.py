"""Unit-diagonal covariance kernels on the angular domain."""
import numpy as np

FINAL_KERNEL = "matern52"
FINAL_KERNEL_LABEL = "Matérn 5/2"
KERNELS = ("gaussian", "matern32", FINAL_KERNEL, "periodic")


def kernel_matrix(name, theta, centers, ell):
    delta = np.asarray(theta, dtype=np.float64)[:, None] - np.asarray(centers, dtype=np.float64)
    if name == "periodic":
        # On the circle, chord length agrees with angle difference at short distances.
        delta = 2*np.sin(0.5*delta)
    distance = np.abs(delta)/ell
    if name in ("gaussian", "periodic"):
        return np.exp(-0.5*distance**2)
    # Cap the polynomial argument where the kernel is already numerically zero.
    if name == "matern32":
        s = np.minimum(np.sqrt(3)*distance, 800.0)
        return (1+s)*np.exp(-s)
    if name == FINAL_KERNEL:
        s = np.minimum(np.sqrt(5)*distance, 800.0)
        return (1+s+s**2/3)*np.exp(-s)
    raise ValueError(f"Unknown kernel {name!r}.")
