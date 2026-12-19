import numpy as np


def get_timeline(tau: int, start: int, end: int):
    n_points = int((end - start) / tau)
    return np.linspace(start=start, stop=end, num=n_points)
