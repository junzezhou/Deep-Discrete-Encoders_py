import numpy as np
import time
import os
from joblib import Parallel, delayed

# === import local modules ===
from utilities.generate_X import generate_X_normal
from utilities.utils import thres
from main_algorithms.Normal.get_SAEM_normal import get_SAEM_normal
from main_algorithms.Normal.Normal_init import Normal_init

# ==============================================================
#                1.  Define true parameter values
# ==============================================================

K2 = 2
K1 = 3 * K2
J = 3 * K1
max_val = 4

# --- B2 construction ---
B2_sub = np.zeros((K1, K2))
for k in range(K2):
    if k + np.floor(K2 / 2) <= K2:
        B2_sub[k + 2 * K2, k] = max_val
        B2_sub[k + 2 * K2 + int(np.floor(K2 / 2)), k] = -max_val / 3
        B2_sub[k + 2 * K2, k + int(np.floor(K2 / 2))] = -max_val / 3
        B2_sub[k + 2 * K2 + int(np.floor(K2 / 2)), k + int(np.floor(K2 / 2))] = max_val
    B2_sub[[k, k + K2], k] = max_val

B2 = np.column_stack([
    np.concatenate([-max_val / 2 * np.ones(K2),
                    -max_val * np.ones(K2),
                    -max_val / 2 * np.ones(K2)]),
    B2_sub
])

# --- B1 construction ---
B1_sub = np.zeros((J, K1))
for k in range(K1):
    if k + np.floor(K1 / 2) <= K1:
        B1_sub[k + 2 * K1, k] = 4
        B1_sub[k + 2 * K1 + int(np.floor(K1 / 2)), k] = -4 / 3
        B1_sub[k + 2 * K1, k + int(np.floor(K1 / 2))] = -4 / 3
        B1_sub[k + 2 * K1 + int(np.floor(K1 / 2)), k + int(np.floor(K1 / 2))] = 4
    B1_sub[[k, k + K1], k] = 4

B1 = np.column_stack([
    np.concatenate([-2 * np.ones(K1),
                    -4 * np.ones(K1),
                    -2 * np.ones(K1)]),
    B1_sub
])

G1 = (B1_sub != 0)
G2 = (B2_sub != 0)
prop_true = 0.5 * np.ones(K2)
gamma = np.ones(J)

# ==============================================================
#                2.  Simulation parameters
# ==============================================================

C = 100
n_vec = [500, 1000, 2000, 4000, 8000]
n_parallel = 6

res_G = np.zeros(5)
res_T = np.zeros(5)
res_time = np.zeros(5)
res_itera = np.zeros(5)


# ==============================================================
#                3.  Define simulation core (single run)
# ==============================================================

def single_run(c, N, K1, K2, J, B1, B2, G1, G2, prop_true, gamma, tol):
    np.random.seed(50 + c)
    X, A1_true, A2_true = generate_X_normal(N, prop_true, B1, B2, gamma)

    epsilon = 1e-4
    lambda_1 = N ** (2 / 8)
    lambda_2 = N ** (2 / 8)
    tau = 3 * N ** (-0.3)

    # spectral initialization
    prop_ini, B1_ini, B2_ini, gamma_ini, A1_est, A2_est, err_G1_ini, err_G2_ini = Normal_init(
        X, K1, K1, K2, B1, B2, G1, G2, epsilon
    )

    start_time = time.time()
    prop_final, B1_final, B2_final, gamma_final, A1_final, A2_final, itera = get_SAEM_normal(
        X, prop_ini, B1_ini, B2_ini, gamma_ini,
        lambda_1, lambda_2, tau, A1_est, A2_est, 1, tol
    )
    time_elapsed = time.time() - start_time

    # --- Compute final errors ---
    B1_est = thres(B1_final, tau)
    B2_est = thres(B2_final, tau)
    gamma_est = gamma

    err_G1_final = np.mean(G1 == (B1_est[:, 1:] != 0))
    err_G2_final = np.mean(G2 == (B2_est[:, 1:] != 0))
    err_G_final = (np.sum(G1 == (B1_est[:, 1:] != 0)) +
                   np.sum(G2 == (B2_est[:, 1:] != 0))) / (J * K1 + K1 * K2)

    mse_theta = (
        np.sum((prop_final - prop_true) ** 2) +
        np.sum((B1_est - B1) ** 2) +
        np.sum((B2_est - B2) ** 2) +
        np.sum((gamma_est - gamma) ** 2)
    ) / (K2 + K1 * (K2 + 1) + J * (K1 + 1) + J)

    print(f"{c}-th iteration complete.")
    return err_G_final, err_G1_final, err_G2_final, mse_theta, time_elapsed, itera


# ==============================================================
#                4.  Main simulation loop
# ==============================================================

for aa, N in enumerate(n_vec):
    tol = K2 / 2
    results = Parallel(n_jobs=n_parallel)(
        delayed(single_run)(c, N, K1, K2, J, B1, B2, G1, G2, prop_true, gamma, tol)
        for c in range(1, C + 1)
    )

    err_G_final, err_G1_final, err_G2_final, mse_theta, time_vec, itera_vec = map(np.array, zip(*results))

    res_G[aa] = np.mean(err_G_final)
    res_T[aa] = np.sqrt(np.mean(mse_theta))
    res_time[aa] = np.mean(time_vec)
    res_itera[aa] = np.mean(itera_vec) - 1

    np.savez(f"Gaussian_sid_SAEM_{N}_{K2}.npz",
             res_G=res_G[aa], res_T=res_T[aa], res_time=res_time[aa],
             res_itera=res_itera[aa],
             err_G1=err_G1_final, err_G2=err_G2_final,
             mse_theta=mse_theta, time_vec=time_vec)

print("Simulation finished for all N.")
