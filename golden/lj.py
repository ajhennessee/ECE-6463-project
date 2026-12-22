import numpy as np

def lj_potential(d, epsilon=1.0, sigma=1.0):
    d = np.asarray(d, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    sr6 = (sigma ** 2 / r2) ** 3
    sr12 = sr6 ** 2
    return 4 * epsilon * (sr12 - sr6)

def lj_force(d, epsilon=1.0, sigma=1.0):
    d = np.asarray(d, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    sr6 = (sigma ** 2 / r2) ** 3
    sr12 = sr6 ** 2
    f_mag = 24 * epsilon * (2 * sr12 - sr6) / r2
    return f_mag[..., np.newaxis] * d
