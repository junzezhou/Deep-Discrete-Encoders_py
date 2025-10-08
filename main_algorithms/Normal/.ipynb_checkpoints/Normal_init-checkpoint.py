import numpy as np
from scipy.linalg import svd
from factor_analyzer.rotator import Rotator  # 提供 varimax 旋转
from utilities.utils import logit, thres
from utilities.munkres import munkres


def Normal_init(X, K1_max, K1, K2, B1, B2, G1, G2, epsilon):
    """
    Algorithm 1: Spectral initialization for Normal-two-latent-layer DDEs

    Parameters
    ----------
    X : ndarray (N, J)
        Continuous observed data.
    K1_max : int
        Upper bound for K1; usually set to K1 if known.
    K1, K2 : int
        True latent dimensions.
    B1, B2 : ndarray
        True coefficients for reference.
    G1, G2 : ndarray
        True layer-wise graph structures.
    epsilon : float
        Truncation threshold for the double SVD.

    Returns
    -------
    prop_ini : ndarray (K2,)
    B1_ini : ndarray (J, K1+1)
    B2_ini : ndarray (K1, K2+1)
    gamma_ini : ndarray (J,)
    A1_est : ndarray (N, K1)
    A2_est : ndarray (N, K2)
    err_G1_ini : float
    err_G2_ini : float
    """

    N, J = X.shape

    # ==========================================================
    # 1st layer
    # ==========================================================
    X_centered = X - np.mean(X, axis=0, keepdims=True)
    _, S, Vt = svd(X_centered, full_matrices=False)
    V = Vt.T

    m = K1_max
    V_top_m = V[:, :m]

    # varimax rotation
    rotator = Rotator(method="varimax", max_iter=1000)
    R_V = rotator.fit_transform(V_top_m[:, :K1_max])

    # threshold small loadings
    B1_est = thres(R_V, 1 / (2.5 * np.sqrt(J)))

    # sign flip correction
    sign_flip = np.sign(np.mean(B1_est, axis=0))
    sign_flip[sign_flip == 0] = 1
    B1_est = B1_est * sign_flip

    # column permutation using munkres
    costmat = np.zeros((K1, K1))
    for k in range(K1):
        pos_idx = np.where(B1[:, k + 1] > 0)[0]
        if len(pos_idx) > 0:
            costmat[k, :] = -np.sum(B1_est[pos_idx, :], axis=0)
    assignment, _ = munkres(costmat)
    B1_est = B1_est[:, assignment]

    # structural error
    err_G1_ini = np.mean(
        (B1_est[:, :min(K1, K1_max)] != 0) == G1[:, :min(K1, K1_max)]
    )

    # estimate A1
    A1_est_nonbin = X_centered @ B1_est @ np.linalg.inv(B1_est.T @ B1_est)
    A1_est = (A1_est_nonbin > 0).astype(float)
    G1_est = (B1_est != 0)

    # re-estimate B1
    A1_centered = A1_est - np.mean(A1_est, axis=0, keepdims=True)
    B1_re_est = (
        np.linalg.inv(A1_centered.T @ A1_centered)
        @ A1_centered.T
        @ X_centered
    ).T
    B1_re_est = thres(B1_re_est * G1_est, 0)
    b1 = np.mean(X, axis=0).reshape(-1, 1) - B1_re_est @ np.mean(A1_est, axis=0).reshape(-1, 1)
    B1_ini = np.hstack([b1, B1_re_est])
    gamma_ini = np.mean((X - np.hstack([np.ones((N, 1)), A1_est]) @ B1_ini.T) ** 2, axis=0)

    # ==========================================================
    # 2nd layer
    # ==========================================================
    U, S, Vt = svd(A1_est, full_matrices=False)
    m = max(K2 + 1, np.sum(S > 1.01 * np.sqrt(N)))
    A1_top_m = U[:, :m] @ np.diag(S[:m]) @ Vt[:m, :]
    A1_trunc = np.clip(A1_top_m, epsilon, 1 - epsilon)

    # 2nd SVD
    A_inv = logit(A1_trunc)
    A_inv_adj = A_inv - np.mean(A_inv, axis=0, keepdims=True)
    _, _, Vt_adj = svd(A_inv_adj, full_matrices=False)
    V_adj = Vt_adj.T

    # trivial case
    if K2 == 1:
        B2_est = V_adj[:, 0:1]
        sign_flip = np.sign(np.mean(B2_est, axis=0))
        sign_flip[sign_flip == 0] = 1
        B2_est = B2_est * sign_flip

        A2_est = A_inv_adj @ B2_est @ np.linalg.inv(B2_est.T @ B2_est)
        A2_est = (A2_est > 0).astype(float)
        A2_centered = A2_est - np.mean(A2_est, axis=0, keepdims=True)
        B2_re_est = (
            np.linalg.inv(A2_centered.T @ A2_centered)
            @ A2_centered.T
            @ A_inv_adj
        ).T / 2
    else:
        # varimax
        rotator = Rotator(method="varimax", max_iter=1000)
        R_V = rotator.fit_transform(V_adj[:, :K2])
        B2_est = thres(R_V, 1 / (3.5 * np.sqrt(K1_max)))

        # sign flip
        sign_flip = np.sign(np.mean(B2_est, axis=0))
        sign_flip[sign_flip == 0] = 1
        B2_est = B2_est * sign_flip

        # permutation
        costmat = np.zeros((K2, K2))
        for k in range(K2):
            pos_idx = np.where(B2[:, k + 1] > 0)[0]
            if len(pos_idx) > 0:
                costmat[k, :] = -np.sum(B2_est[pos_idx, :], axis=0)
        assignment, _ = munkres(costmat)
        B2_est = B2_est[:, assignment]
        G2_est = (B2_est != 0).astype(float)

        # estimate A2
        A2_est = A_inv_adj @ B2_est @ np.linalg.inv(B2_est.T @ B2_est)
        A2_est = (A2_est > 0).astype(float)

        # re-estimate B2
        A2_centered = A2_est - np.mean(A2_est, axis=0, keepdims=True)
        B2_re_est = (
            np.linalg.inv(A2_centered.T @ A2_centered)
            @ A2_centered.T
            @ A_inv_adj
        ).T / 2

        # reorder columns
        for k in range(K2):
            pos_idx = np.where(B2[:, k + 1] > 0)[0]
            if len(pos_idx) > 0:
                costmat[k, :] = -np.sum(B2_re_est[pos_idx, :], axis=0)
        assignment, _ = munkres(costmat)
        B2_re_est = B2_re_est[:, assignment]

        # ensure diagonal dominance
        for k in range(K2):
            B2_re_est[k, k] = max(B2_re_est[k, k], 2.5)

    # final assembly
    b2 = np.mean(A_inv_adj, axis=0).reshape(-1, 1) - B2_re_est @ np.mean(A2_est, axis=0).reshape(-1, 1)
    B2_ini = np.hstack([b2, B2_re_est])
    err_G2_ini = np.mean((B2_ini[:, 1:K2 + 1] != 0) == G2[:, :K2])

    prop_ini = np.mean(A2_est > 0, axis=0)

    return prop_ini, B1_ini, B2_ini, gamma_ini, A1_est, A2_est, err_G1_ini, err_G2_ini
