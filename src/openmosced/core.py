"""MOSCED equation for the limiting activity coefficient of solute 2 in solvent 1 (numpy).

Same functional form as Lazzaroni et al. (2005), with all universal constants taken from the fitted parameter set.
"""
import numpy as np

R = 8.3144598   # J/(mol K); volumes in cm3/mol and parameters in (J/cm3)^0.5 give v*p^2/(RT) dimensionless


def ln_gamma_inf(p2, p1, v2, v1, T, u):
    """p = (lambda, tau, q, alpha, beta); u = 12 universal constants
    [T_ref, alpha_exp, beta_exp, tau_exp, psi_const, xi_poly, xi_exp_coef, xi_exp_factor, aa_base, aa_factor,
     pol_base, pol_factor]. T may be an array."""
    T = np.asarray(T, float)
    T_ref, a_e, b_e, t_e, psi_c, xi_p, xi_e, xi_f, aa_b, aa_f, pol_b, pol_f = u
    l1, t1, q1, a1, b1 = p1
    l2, t2, q2, a2, b2 = p2
    r = T_ref / T
    a1T, a2T = a1 * r ** a_e, a2 * r ** a_e
    b1T, b2T = b1 * r ** b_e, b2 * r ** b_e
    t1T, t2T = t1 * r ** t_e, t2 * r ** t_e
    POL = q1 ** 4 * (pol_b - pol_b * np.exp(-pol_f * t1T ** 3)) + 1
    psi1 = POL + psi_c * a1T * b1T
    xi1 = xi_p * (POL - 1) + ((1 + xi_e) - xi_e * np.exp(-xi_f * np.maximum(a1T * b1T, 1e-12) ** 1.5)) ** (r ** 2)
    aa = aa_b - aa_f * (t2T ** 2 + a2T * b2T)
    v21 = (v2 / v1) ** aa
    d12 = np.log(v21) + 1 - v21
    res = (l1 - l2) ** 2 + q1 ** 2 * q2 ** 2 * (t1T - t2T) ** 2 / psi1 + (a1T - a2T) * (b1T - b2T) / xi1
    return v2 / (R * T) * res + d12
