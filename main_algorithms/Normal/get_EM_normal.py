# utilities/get_EM_normal.py
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize

from utilities.utils import TLP, thres, binary

def get_EM_normal(X, prop_in, B1_in, B2_in, gamma_in, pen_1, pen_2, tau, tol):
    """
    Algorithm 6 (Basic PEM) for Normal-two-latent-layer DDEs (MATLAB → Python)

    Parameters
    ----------
    X : (N, J) float
        连续观测矩阵
    prop_in : (K2,) float
        A2 各位的先验概率初始化（Bernoulli 概率）
    B1_in : (J, K1+1) float
        生成 X 的系数，含截距列
    B2_in : (K1, K2+1) float
        生成 A1 的系数，含截距列
    gamma_in : (J,) float
        各特征的方差初始化
    pen_1, pen_2 : float
        TLP 正则权重
    tau : float
        TLP 截断阈值；同时阈值化 B1/B2 的非截距项
    tol : float
        对数似然增量的收敛阈值

    Returns
    -------
    prop : (K2,) float
    B1 : (J, K1+1) float
    B2 : (K1, K2+1) float
    gamma : (J,) float
    loglik : float
    itera : int
    """
    X = np.asarray(X, dtype=float)
    N, J = X.shape
    prop = np.asarray(prop_in, dtype=float).copy()          # (K2,)
    B1 = np.asarray(B1_in, dtype=float).copy()              # (J, K1+1)
    B2 = np.asarray(B2_in, dtype=float).copy()              # (K1, K2+1)
    gamma = np.asarray(gamma_in, dtype=float).copy()        # (J,)

    K2 = prop.shape[0]
    K1 = B1.shape[1] - 1

    # --- 所有 A2 与 A1 的枚举状态（按行表示二进制）---
    A2 = binary(np.arange(2**K2), K2)
    A2_long = np.column_stack([np.ones((2**K2, 1)), A2])

    A1 = binary(np.arange(2**K1), K1)
    A1_long = np.column_stack([np.ones((2**K1, 1)), A1])

    # --- 迭代设置 ---
    itera = 0
    loglik = 0.0
    iter_indicator = True

    # 盒约束（与 MATLAB lb/ub 一致）
    lb_1 = np.concatenate([ -10*np.ones(1), -10*np.ones(K1) ])     # (K1+1,)
    ub_1 =  10*np.ones(K1+1)
    bounds_1 = tuple((l, u) for l, u in zip(lb_1, ub_1))

    lb_2 = np.concatenate([ -10*np.ones(1), -10*np.ones(K2) ])     # (K2+1,)
    ub_2 =  10*np.ones(K2+1)
    bounds_2 = tuple((l, u) for l, u in zip(lb_2, ub_2))

    # ============= EM 主循环 =============
    while iter_indicator:
        old_loglik = loglik

        # ---------- E-step ----------
        A = 2**K1
        B = 2**K2
        phi = np.zeros((N, A, B), dtype=float)

        # 预计算常量
        log_gamma_sum = np.sum(np.log(gamma))  # 标量
        inv_gamma = 1.0 / gamma               # (J,)

        # 枚举 a,b
        for a_idx in range(A):
            # lambda: (J,) = [1,A1(a,:)] @ B1'   -> (K1+1,) @ (K1+1,J)
            lam = A1_long[a_idx, :] @ B1.T     # (J,)
            # term1_n: N×1，-1/2 * [ sum_j ((X(n,j)-lam(j))^2 / gamma_j) + sum log gamma ]
            diff = X - lam.reshape(1, J)
            term1 = -0.5 * ( np.sum((diff**2) * inv_gamma.reshape(1, J), axis=1) + log_gamma_sum )  # (N,)

            for b_idx in range(B):
                # eta: (K1,) = [1,A2(b,:)] @ B2'  -> (K2+1,) @ (K2+1, K1)
                eta = A2_long[b_idx, :] @ B2.T   # (K1,)
                term2 = np.sum(A1[a_idx, :] * eta) - np.sum(np.log1p(np.exp(eta)))  # 标量

                # 先验项 log p(A2=b | prop)
                lp = np.sum(np.log(prop) * A2[b_idx, :] + np.log(1 - prop) * (1 - A2[b_idx, :]))  # 标量

                tmp = term1 + (term2 + lp)  # (N,), 每个样本同加常数项
                phi[:, a_idx, b_idx] = np.exp(tmp)

        # 对每个样本归一化
        sum_ab = np.sum(phi, axis=(1, 2))  # (N,)
        loglik = float(np.sum(np.log(sum_ab)))
        phi /= sum_ab.reshape(N, 1, 1)

        # 汇总量
        xi = np.sum(phi, axis=(0, 1))                     # (B,)
        psi = np.zeros((K1, B), dtype=float)              # (K1, B)
        for a0 in range(K1):
            # sum(phi(:,:,b),1) 是 (1×A)，再与 A1(:,a0) 点乘
            col = A1[:, a0].reshape(A, 1)                 # (A,1)
            for b_idx in range(B):
                psi[a0, b_idx] = float( (np.sum(phi[:, :, b_idx], axis=0).reshape(A,1) * col).sum() )

        psi_2 = np.sum(phi, axis=(0,1))                   # (B,), 与 xi 相同
        pi = np.sum(phi, axis=2)                          # (N, A)

        # ---------- M-step ----------
        # 更新 prop（K2 个独立的 Bernoulli 概率）
        # prop_k = (xi · A2[:,k]) / N
        prop_update = (xi.reshape(1, B) @ A2).reshape(K2,) / float(N)

        # 更新 B1, gamma
        B1_update = np.zeros_like(B1)
        for j in range(J):
            Xj = X[:, j:j+1]          # (N,1)，广播到 (N,A) 使用
            # 目标：pen * TLP(x) + sum_{n,a} (Xj - x·A1_long')^2 * pi
            def obj_B1(x):
                x = np.asarray(x, dtype=float)
                penalty = pen_1 * TLP(x, tau)
                eta = x @ A1_long.T                # (A,)
                resid = Xj - eta.reshape(1, -1)    # (N, A)
                return float(penalty + np.sum((resid**2) * pi))

            res = minimize(obj_B1, B1[j, :], method="L-BFGS-B",
                           bounds=bounds_1, options=dict(maxiter=20, disp=False))
            opt = res.x
            B1_update[j, :] = opt

            # gamma_j = (1/N) * sum_{n,a} (X(n,j) - opt·A1_long')^2 * pi(n,a)
            eta_opt = opt @ A1_long.T              # (A,)
            resid = Xj - eta_opt.reshape(1, -1)    # (N, A)
            gamma[j] = float(np.sum((resid**2) * pi) / float(N))

        # 更新 B2（K1 行分别优化）
        B2_update = np.zeros_like(B2)
        for k in range(K1):
            psi_k = psi[k, :].reshape(1, -1)       # (1, B)
            # 目标：pen*TLP(x) - [ eta·psi_k' - log(1+exp(eta))·psi_2 ]
            def obj_B2(x):
                x = np.asarray(x, dtype=float)
                penalty = pen_2 * TLP(x, tau)
                eta = x @ A2_long.T                # (B,)
                obj = float(np.sum(eta * psi_k) - np.sum(np.log1p(np.exp(eta)) * psi_2))
                return float(penalty - obj)

            res2 = minimize(obj_B2, B2[k, :], method="L-BFGS-B",
                            bounds=bounds_2, options=dict(maxiter=20, disp=False))
            B2_update[k, :] = res2.x

        # ---------- 收敛与阈值 ----------
        err = loglik - old_loglik
        prop = prop_update
        B1 = np.column_stack([B1_update[:, :1], thres(B1_update[:, 1:], tau)])
        B2 = np.column_stack([B2_update[:, :1], thres(B2_update[:, 1:], tau)])

        itera += 1
        # print(f"EM Iteration {itera}\t Err {err:.1f}, {loglik:.1f}")
        iter_indicator = (abs(err) > tol) and (itera < 50)

    return prop, B1, B2, gamma, float(loglik), itera

