import matplotlib.pyplot as plt
import numpy as np


class ERK:
    def __init__(self, start_t, tau, start_vec, func, time):
        self.A = np.array(
            [[0, 0, 0, 0], [1 / 2, 0, 0, 0], [0, 1 / 2, 0, 0], [0, 0, 1, 0]],
            dtype=("float64"),
        )
        self.b = np.array([1 / 6, 1 / 3, 1 / 3, 1 / 6], dtype=("float64"))
        self.c = np.array([0, 1 / 2, 1 / 2, 1], dtype=("float64"))
        self.t = start_t
        self.tau = tau
        self.start_vec = start_vec
        self.f = func
        self.T = time

        # Computation parameters and dimensions
        self.s_dim = self.A.shape[0]
        self.u_dim = self.start_vec.shape[0]
        self.steps = int(self.T / self.tau)
        self.solved = False

    def _calculate_k(self, t, u):
        self.k = np.zeros((self.s_dim, self.u_dim), dtype=("float64"))
        self.k[0] = self.f(t, u)
        # compute k's according to runge-kutta scheme
        for i in range(1, self.s_dim):
            sum_ak = 0
            for j in range(i):
                sum_ak += self.A[i][j] * self.k[j]
            self.k[i] += self.f(t + self.tau * self.c[i], u + self.tau * sum_ak)

    def _compute_discrete_evo(self):
        self.discrete_evo = np.zeros((self.steps, self.u_dim))
        self.discrete_evo[0] = self.start_vec
        for i in range(1, self.steps):
            # compute new k's
            self._calculate_k(t=self.tau * i, u=self.discrete_evo[i - 1])
            # compute next step
            self.discrete_evo[i] += self.discrete_evo[i - 1] + self.tau * np.dot(
                self.b, self.k
            )
        self.solved = True

    def discrete_evo(self):
        if not self.solved:
            self._compute_discrete_evo()
        return self.discrete_evo

    def plot_solution_3D(self):
        if self.u_dim != 3:
            raise ValueError(
                f"plot_solution_3D() requires a system of dimension 3,\
                      current dimensio is {self.u_dim}"
            )

        if not self.solved:
            self._compute_discrete_evo()

        alpha = 0.9
        fig = plt.figure(figsize=(9 * alpha, 6 * alpha))
        ax = fig.add_subplot(projection="3d")
        ax.plot(
            self.discrete_evo[: self.steps, 0],
            self.discrete_evo[: self.steps, 1],
            self.discrete_evo[: self.steps, 2],
            color="green",
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title("ERK-Solution")
        plt.show()
