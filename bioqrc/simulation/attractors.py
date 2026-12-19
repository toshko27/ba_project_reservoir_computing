import numpy as np


def lorenz(tcurr, uvec, sigma=10.0, rho=28.0, beta=8 / 3):
    x, y, z = uvec
    f1 = sigma * (y - x)
    f2 = (rho - z) * x - y
    f3 = x * y - beta * z
    return np.array([f1, f2, f3])


def rucklidge(tcurr, uvec, kappa=2.0, lamda=6.7):
    x, y, z = uvec
    f1 = -kappa * x + lamda * y - y * z
    f2 = x
    f3 = -z + y**2
    return np.array([f1, f2, f3])


def roessler(tcurr, uvec, sigma=0.2, rho=0.2, beta=5.7):
    x, y, z = uvec
    f1 = -y - z
    f2 = x + sigma * y
    f3 = rho + z * (x - beta)
    return np.array([f1, f2, f3])
