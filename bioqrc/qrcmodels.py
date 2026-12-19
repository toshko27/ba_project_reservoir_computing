import jax
import jax.numpy as jnp
import numpy as np
import scipy as sp
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge

from bioqrc.utils import (
    convert_to_density_sequence,
    feed_forward_single_reservoir,
    partial_trace,
    predictor_single_reservoir,
    ridge_closed_form,
)

jax.config.update("jax_enable_x64", True)


class QRCBase:
    def __init__(
        self, n_qubits, virtual_nodes, tau, max_energy, data_dim, ranseed, beta: int = 0
    ):
        self.n_qubits = n_qubits
        self.virtual_nodes = virtual_nodes
        self.dim = 2**n_qubits
        self.data_dim = data_dim
        self.reservoir_units = n_qubits - data_dim
        self.trained = False

        self.max_energy = max_energy
        self.tau = tau
        self.beta = beta

        # Build operators + initial density matrix
        self._build_ops()
        self._init_density()

        # Build Hamiltonian + evolution operator
        self._set_seed(ranseed)
        self.hamiltonian = self._build_hamiltonian()
        self._build_time_evolution()

    def _set_seed(self, ranseed: int):
        if ranseed is not None and ranseed >= 0:
            np.random.seed(ranseed)

    def _build_ops(self):
        identity = np.array([[1, 0], [0, 1]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        P0 = np.array([[1, 0], [0, 0]], dtype=complex)
        P1 = np.array([[0, 0], [0, 1]], dtype=complex)

        self.Zops = [1] * self.n_qubits
        self.Xops = [1] * self.n_qubits
        self.P0op = [1]
        self.P1op = [1]

        for cidx in range(self.n_qubits):
            for qidx in range(self.n_qubits):
                if cidx == qidx:
                    self.Xops[qidx] = np.kron(self.Xops[qidx], X)
                    self.Zops[qidx] = np.kron(self.Zops[qidx], Z)
                else:
                    self.Xops[qidx] = np.kron(self.Xops[qidx], identity)
                    self.Zops[qidx] = np.kron(self.Zops[qidx], identity)

            if cidx == 0:
                self.P0op = np.kron(self.P0op, P0)
                self.P1op = np.kron(self.P1op, P1)
            else:
                self.P0op = np.kron(self.P0op, identity)
                self.P1op = np.kron(self.P1op, identity)

    def _init_density(self):
        rho = np.zeros((self.dim, self.dim), dtype=complex)
        rho[0, 0] = 1.0
        self.first_rho = rho.copy()
        self.last_rho = rho.copy()

    def _build_hamiltonian(self):
        H = np.zeros((self.dim, self.dim), dtype=complex)

        # local Z fields
        for idx in range(self.n_qubits):
            coeff = (np.random.rand() - 0.5) * 2 * self.max_energy
            H += coeff * self.Zops[idx]

        # two-body XX interactions
        for idx1 in range(self.n_qubits):
            for idx2 in range(idx1 + 1, self.n_qubits):
                coef = (np.random.rand() - 0.5) * 2 * self.max_energy
                H += coef * (self.Xops[idx1] @ self.Xops[idx2])

        return H

    def _build_time_evolution(self):
        self.ratio = float(self.tau) / float(self.virtual_nodes)
        self.Uop = sp.linalg.expm(-1j * self.hamiltonian * self.ratio)


class QRC(QRCBase):
    def __init__(self, n_qubits, virtual_nodes, tau, max_energy, data_dim, ranseed):
        super().__init__(n_qubits, virtual_nodes, tau, max_energy, data_dim, ranseed)

    def step_forward(self, curr_rho, input_signal_density):
        Uop = self.Uop
        rho = curr_rho
        reservoir_units = self.n_qubits - self.data_dim
        # introducing novel data into the system
        partial_rho = partial_trace(
            rho, keep=[1], dims=[2**self.data_dim, 2**reservoir_units], optimize=False
        )
        rho = np.kron(input_signal_density, partial_rho)

        measured_signals = []
        for v in range(self.virtual_nodes):
            # Time evolution
            rho = Uop @ rho @ Uop.T.conj()
            # rho = evolve(Uop, rho)
            for qidx in range(self.n_qubits):
                # Signal measurement
                expectation_value = np.real(np.trace(self.Zops[qidx] @ rho))
                measured_signals.append(expectation_value)
        return rho, measured_signals

    def feed_forward(self, input_sequence, use_lastrho=False):
        sequence_length = input_sequence.shape[0]
        curr_rho = self.first_rho.copy()
        if use_lastrho:
            curr_rho = self.last_rho.copy()

        output_singals = []
        for step in range(0, sequence_length):
            input_signal = input_sequence[step]
            curr_rho, output_signal = self.step_forward(curr_rho, input_signal)

            output_singals.append(output_signal)

        output_singals = np.array(output_singals)
        self.last_rho = curr_rho.copy()

        bias_term = np.ones((sequence_length, 1))
        output_singals = np.hstack([output_singals, bias_term])
        return output_singals

    def train(self, input_sequence, output_sequence, beta=0):
        X = self.feed_forward(input_sequence, use_lastrho=False)
        Y = np.array(output_sequence)

        XTX = X.T @ X
        XTY = X.T @ Y
        ridge = Ridge(alpha=beta, fit_intercept=False, copy_X=True)
        ridge.fit(XTX, XTY)
        self.W_out = np.array(ridge.coef_)
        self.trained = True
        return

    def predict(self, init_input, steps=1000, use_lastrho=True):
        if not self.trained:
            raise NotFittedError(
                "This model is not trained yet. Call before 'predict'!"
            )
        pred_sequence = np.empty((steps, self.data_dim))

        pred_step = self._prediction_step(
            init_input, use_lastrho=True, coordinates=False
        )
        pred_sequence[0] = pred_step
        for step in range(1, steps):
            pred_step = self._prediction_step(pred_step, use_lastrho=use_lastrho)
            pred_sequence[step] = pred_step
        return np.asarray(pred_sequence)

    def _prediction_step(self, input_step, use_lastrho=True, coordinates=True):
        density_input = input_step
        if coordinates:
            density_input = convert_to_density_sequence(density_input)
        X = self.feed_forward(density_input, use_lastrho=use_lastrho)
        result = np.asarray(X @ self.W_out.T)
        if result.ndim == 1:
            return result[None, :]
        return result


class QRCJ(QRCBase):
    def __init__(
        self, n_qubits, virtual_nodes, tau, max_energy, data_dim, ranseed, beta=0
    ):
        super().__init__(
            n_qubits, virtual_nodes, tau, max_energy, data_dim, ranseed, beta
        )

    def train(self, input_series, output_series):
        curr_rho = self.first_rho.copy()
        last_rho, X = feed_forward_single_reservoir(
            Uop=self.Uop,
            Zops=self.Zops,
            rho=curr_rho,
            input_series=input_series,
            data_dim=self.data_dim,
            reservoir_units=self.reservoir_units,
            virtual_nodes=self.virtual_nodes,
        )
        Y = jnp.array(output_series)
        self.W_out = ridge_closed_form(X, Y, self.beta)
        self.last_rho = last_rho
        self.trained = True
        return

    def predict(self, init_input, steps):
        """init_input: should not be be in density format"""
        if not self.trained:
            raise NotFittedError(
                "This model is not trained yet. Call before 'predict'!"
            )
        curr_rho = self.last_rho.copy()
        prediction_fn = predictor_single_reservoir(
            Uop=self.Uop,
            Zops=self.Zops,
            W_out=self.W_out,
            data_dim=self.data_dim,
            reservoir_units=self.reservoir_units,
            virtual_nodes=self.virtual_nodes,
            sequence_length=steps,
        )
        last_rho, prediction = prediction_fn(curr_rho, init_input)
        self.last_rho = last_rho
        return prediction


class QRCCrossMap(QRCBase):
    def __init__(
        self, n_qubits, virtual_nodes, tau, max_energy, data_dim, ranseed, beta=0
    ):
        super().__init__(
            n_qubits, virtual_nodes, tau, max_energy, data_dim, ranseed, beta
        )

    def train(self, input_series, output_series):
        curr_rho = self.first_rho.copy()
        last_rho, X = feed_forward_single_reservoir(
            Uop=self.Uop,
            Zops=self.Zops,
            rho=curr_rho,
            input_series=input_series,
            data_dim=self.data_dim,
            reservoir_units=self.reservoir_units,
            virtual_nodes=self.virtual_nodes,
        )
        Y = jnp.array(output_series)
        self.W_out = ridge_closed_form(X, Y, self.beta)
        self.last_rho = last_rho
        self.trained = True
        return

    def predict_crossmap(self, input_series):
        if not self.trained:
            raise NotFittedError(
                "This model is not trained yet. Call before 'predict'!"
            )
        curr_rho = self.last_rho.copy()
        prediction_fn = predictor_single_reservoir(
            Uop=self.Uop,
            Zops=self.Zops,
            W_out=self.W_out,
            data_dim=self.data_dim,
            reservoir_units=self.reservoir_units,
            virtual_nodes=self.virtual_nodes,
            sequence_length=1,
        )

        def scan_body(scan_rho, input_step):
            next_rho, pred = prediction_fn(scan_rho, input_step)
            return next_rho, pred

        last_rho, outputs = jax.lax.scan(f=scan_body, init=curr_rho, xs=input_series)
        self.last_rho = last_rho
        jax.debug.print("Cross map prediction completed")
        return outputs
