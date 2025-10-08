# utilities/get_SAEM_normal.py
import numpy as np
from scipy.optimize import minimize
from utilities.utils import TLP, thres, logistic
from main_algorithms.Normal.F_1_SAEM import F_1_SAEM
from main_algorithms.Normal.F_2_SAEM import F_2_SAEM

def get_SAEM_normal(X, prop_in, B1_in, B2_in, gamma_in,
                    pen_1, pen_2, tau, A1_in, A2_in, C, tol):
    """
    Penalized SAEM algorithm for Normal-two-latent-layer DDEs.
    Translation of MATLAB get_SAEM_normal.m

    Parameters
    ----------
    X : (N, J) ndarray
        Continuous data matrix.
    prop_in : (K2,) ndarray
        Initial Bernoulli probabilities for A2.
    B1_in : (J, K1+1) ndarray
        Coefficients for X | A1 (with intercept).
    B2_in : (K1, K2+1) ndarray
        Coefficients for A1 | A2 (with intercept).
    gamma_in : (J,) ndarray
        Variance vector for X.
    pen_1, pen_2 : float
        TLP penalty magnitudes.
    tau : float
        Threshold for truncation and coefficient shrinkage.
    A1_in : (N, K1) ndarray
        Initial binary matrix for A1.
    A2_in : (N, K2) ndarray
        Initial binary matrix for A2.
    C : int
        Number of stochastic approximation samples.
    tol : float
        Convergence tolerance.

    Returns
    -------
    prop, B1, B2, gamma, A1_new, A2_new, t
    """

    N, J = X.shape
    K2 = prop_in.shape[0]
    K1 = B1_in.shape[1] - 1

    # --- initialization ---
    prop = prop_in.copy()
    B1 = B1_in.copy()
    B2 = B2_in.copy()
    gamma = gamma_in.copy()
    A1_new = A1_in.copy()
    A2_new = A2_in.copy()

    t = 1
    iter_indicator = True

    prop_update = prop.copy()
    B1_update = np.zeros_like(B1)
    B2_update = np.zeros_like(B2)
    gamma_update = np.zeros_like(gamma)

    # --- optimization bounds ---
    lb_1 = np.concatenate([-10*np.ones(1), -10*np.ones(K1)])
    ub_1 = 10*np.ones(K1+1)
    bounds_1 = list(zip(lb_1, ub_1))

    lb_2 = np.concatenate([-10*np.ones(1), -10*np.ones(K2)])
    ub_2 = 10*np.ones(K2+1)
    bounds_2 = list(zip(lb_2, ub_2))

    # --- containers ---
    A1_sample_long = np.zeros((N, K1+1, C))
    A2_sample_long = np.zeros((N, K2+1, C))
    ber_1 = np.zeros((N, K1))
    ber_2 = np.zeros((N, K2))
    p = np.zeros((N, K1))
    q = np.zeros((N, K2))

    # --- old objective memory for stochastic approximation ---
    f_old_1 = [lambda x: 0 for _ in range(J)]
    f_old_2 = [lambda x: 0 for _ in range(K1)]

    # --- penalty helper ---
    def ftn_pen_1(x): return pen_1 * TLP(x[1:], tau)
    def ftn_pen_2(x): return pen_2 * TLP(x[1:], tau)

    # ============================================================
    #                        MAIN LOOP
    # ============================================================
    while iter_indicator:
        A1_old = A1_new.copy()
        A2_old = A2_new.copy()

        # ---------------- Simulation step ----------------
        for i in range(N):
            # ---- compute conditionals for A2 ----
            for l in range(K2):
                A2_i = A2_old[i, :].copy()
                # η_1, η_0: (K1,)
                A2_i[l] = 1
                eta_1 = B2 @ np.concatenate(([1], A2_i))
                A2_i[l] = 0
                eta_0 = B2 @ np.concatenate(([1], A2_i))

                term1 = np.log(prop[l] / (1 - prop[l]))
                term2 = np.sum(A1_old[i, :] * B2[:, l+1])
                term3 = np.sum(np.log((1 + np.exp(eta_1)) / (1 + np.exp(eta_0))))
                ber_2[i, l] = logistic(term1 + term2 - term3)

            # ---- compute conditionals for A1 ----
            for k in range(K1):
                A1_i = A1_old[i, :].copy()
                # indices other than k
                mask = np.ones(K1, dtype=bool)
                mask[k] = False

                term_b2 = np.dot(np.concatenate(([1], A2_old[i, :])), B2[k, :])
                # reconstruct part for variance term
                part1 = B1[:, k+1] ** 2
                part2 = 2 * (X[i, :] - B1[:, np.concatenate(([True], mask))] @ np.concatenate(([1], A1_i[mask])))
                term_b1 = np.sum((part1 - part2 * B1[:, k+1]) / gamma)
                ber_1[i, k] = logistic(term_b2 - term_b1 / 2)

        # ---- sample latent variables ----
        for c in range(C):
            A2_sample_long[:, :, c] = np.column_stack((np.ones(N), (np.random.rand(N, K2) < ber_2).astype(float)))
            A1_sample_long[:, :, c] = np.column_stack((np.ones(N), (np.random.rand(N, K1) < ber_1).astype(float)))

        # ---- update stochastic approximation moments ----
        p = (1 - 1/t) * p + (1/t) * ber_1
        q = (1 - 1/t) * q + (1/t) * ber_2

        # ---------------- M-step ----------------
        prop_update = np.sum(q, axis=0) / N

        # ---- B1 and gamma ----
        for j in range(J):
            # MARK j -> j:j+1
            Xj = X[:, j:j+1]
            f_loglik = F_1_SAEM(Xj, A1_sample_long, N, K1, C)
            f_old_1[j] = lambda x, f_old_1=f_old_1[j], f_loglik=f_loglik: \
                (1 - 1/t) * f_old_1(x) + (1/t) * f_loglik(x)
            f_j = lambda x, f_old_1=f_old_1[j]: f_old_1(x) + ftn_pen_1(x)

            res = minimize(f_j, B1[j, :], method='L-BFGS-B', bounds=bounds_1,
                           options=dict(maxiter=10, disp=False))
            opt = res.x
            B1_update[j, :] = opt

            # recompute γ_j
            eta = np.sum(A1_sample_long * opt.reshape(1, K1+1, 1), axis=1)
            gamma_update[j] = np.sum((Xj.reshape(-1, 1) - eta) ** 2) / (N * C)

        # ---- B2 ----
        for k in range(K1):
            A1_sample_k = A1_sample_long[:, k+1, :].reshape(N, C)
            f_loglik = F_2_SAEM(A1_sample_k, A2_sample_long, N, K2, C)
            f_old_2[k] = lambda x, f_old_2=f_old_2[k], f_loglik=f_loglik: \
                (1 - 1/t) * f_old_2(x) + (1/t) * f_loglik(x)
            f_k = lambda x, f_old_2=f_old_2[k]: f_old_2(x) + ftn_pen_2(x)

            res2 = minimize(f_k, B2[k, :], method='L-BFGS-B', bounds=bounds_2,
                            options=dict(maxiter=10, disp=False))
            B2_update[k, :] = res2.x

        # ---------------- Convergence ----------------
        err = np.sqrt(
            np.linalg.norm(prop - prop_update) ** 2 +
            np.linalg.norm(B1 - B1_update) ** 2 +
            np.linalg.norm(B2 - B2_update) ** 2 +
            np.linalg.norm(gamma - gamma_update) ** 2
        )

        # Update latent means
        A1_new = (np.mean(A1_sample_long[:, 1:, :], axis=2) > 0.5).astype(float)
        A2_new = (np.mean(A2_sample_long[:, 1:, :], axis=2) > 0.5).astype(float)

        # Parameter updates with thresholding
        prop = prop_update
        B1 = np.column_stack([B1_update[:, :1], thres(B1_update[:, 1:], tau)])
        B2 = np.column_stack([B2_update[:, :1], thres(B2_update[:, 1:], tau)])
        gamma = gamma_update.copy()

        t += 1
        print(f"EM Iteration {t},\t Err {err:.1f}")
        iter_indicator = (abs(err) > tol) and (t < 50)

    return prop, B1, B2, gamma, A1_new, A2_new, t
