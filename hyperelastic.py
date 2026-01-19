import numpy as np


def neohookean_pk1_1d(F: float, mu: float, lam: float):
    """Uniaxial constrained Neo-Hookean strain energy: W = 0.5*mu*(F^2 - 1 - 2 ln F) + 0.5*lam*(ln F)^2."""
    P = mu * (F - 1.0 / F) + lam * np.log(F) / F
    dPdF = mu * (1.0 + 1.0 / (F * F)) + lam * (1.0 - np.log(F)) / (F * F)
    return float(P), float(dPdF)


def solve_hyperelastic_bar_fem(n_elem: int = 16, L: float = 1.0, mu: float = 10.0, lam: float = 15.0, end_force: float = 6.0):
    X = np.linspace(0.0, L, n_elem + 1)
    h = L / n_elem
    u = np.zeros(n_elem + 1)

    for load_step in np.linspace(0.2, 1.0, 5):
        f_ext = np.zeros(n_elem + 1)
        f_ext[-1] = load_step * end_force
        for _ in range(20):
            f_int = np.zeros(n_elem + 1)
            K = np.zeros((n_elem + 1, n_elem + 1))
            for e in range(n_elem):
                F_el = 1.0 + (u[e + 1] - u[e]) / h
                if F_el <= 0.05:
                    raise ValueError("Element inversion detected")
                P, dPdF = neohookean_pk1_1d(F_el, mu, lam)
                f_int[e] -= P
                f_int[e + 1] += P
                ke = (dPdF / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])
                K[e:e+2, e:e+2] += ke

            res = f_int[1:] - f_ext[1:]
            if np.linalg.norm(res) < 1e-10:
                break
            du = np.linalg.solve(K[1:, 1:], -res)
            u[1:] += du

    return X, u
