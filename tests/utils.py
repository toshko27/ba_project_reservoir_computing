import numpy as np


def single_qubit_density_old(x: int):
    x_curr = float(x)
    a = 1.0 - x_curr
    c = np.sqrt(np.clip(x_curr * a, 0.0, None))
    return np.array([[a, c], [c, x_curr]])


def convert_to_density_sequence_old(input_seq):
    # transform the original input sequence into a rho-matrix input sequence
    density_sequence = []
    for input_state in input_seq:
        rho = single_qubit_density_old(input_state[0])
        for x in input_state[1:]:
            rho = np.kron(rho, single_qubit_density_old(x))
        density_sequence.append(rho)
    return np.array(density_sequence)
