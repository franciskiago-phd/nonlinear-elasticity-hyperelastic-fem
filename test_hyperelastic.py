import numpy as np
from hyperelastic import solve_hyperelastic_bar_fem, neohookean_pk1_1d


def test_hyperelastic_tension_and_compression_asymmetry():
    X, u_tens = solve_hyperelastic_bar_fem(n_elem=12, mu=10.0, lam=15.0, end_force=12.0)
    _, u_comp = solve_hyperelastic_bar_fem(n_elem=12, mu=10.0, lam=15.0, end_force=-12.0)
    # Stiffening in compression keeps |u_comp(-F)| < |u_tens(+F)|
    assert abs(u_comp[-1]) < abs(u_tens[-1])
    F_tip = 1.0 + (u_tens[-1] - u_tens[-2]) / (X[1] - X[0])
    P_tip, _ = neohookean_pk1_1d(F_tip, mu=10.0, lam=15.0)
    assert abs(P_tip - 12.0) < 1e-9
