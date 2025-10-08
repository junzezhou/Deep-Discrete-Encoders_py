# Fun_1_TLP_EM.py; Fun_2_TLP_EM.py;

# utilities/Fun_1_TLP_EM.py
import numpy as np
from utilities.utils import TLP   # 假设同目录下已有 TLP.py

def Fun_1_TLP_EM(X_j, A1_long, pi, pen, tau):
    """
    返回一个闭包 loglike(x)，对应 MATLAB: f = @loglike
    计算加上 Truncated L1 Penalty (TLP) 的加权平方误差目标。

    参数
    ----
    X_j : array-like, shape (n_obs, n_comp)
        当前第 j 个特征的观测矩阵。
    A1_long : array-like, shape (K1+1, n_obs)
        A1 的长格式矩阵（每列对应一组观测；含截距）。
        注意 MATLAB 中 `x * A1_long'` 相当于 Python 的 `x @ A1_long.T`
    pi : array-like, shape (n_obs, n_comp)
        权重矩阵 π，用于加权平方误差项。
    pen : float
        惩罚系数 λ。
    tau : float
        TLP 截断阈值。

    返回
    ----
    loglike : callable
        接受参数向量 x (长度 K1+1)，返回加权平方误差 + TLP 惩罚。
    """
    X_j = np.asarray(X_j, dtype=float)
    A1_long = np.asarray(A1_long, dtype=float)
    pi = np.asarray(pi, dtype=float)

    def loglike(x):
        """
        x : array-like, shape (K1+1,)
            参数向量（含截距）
        返回
        ----
        ll : float
            目标函数值 = 惩罚项 + 加权误差项
        """
        x = np.asarray(x, dtype=float)
        # 计算 TLP 惩罚
        penalty = pen * TLP(x, tau)

        # eta = x * A1_long'
        eta = x @ A1_long.T  # shape (n_obs, n_comp)

        # obj = sum((X_j - eta).^2 .* pi, 'all');
        resid = X_j - eta
        obj = np.sum((resid ** 2) * pi)

        ll = penalty + obj
        return float(ll)

    return loglike

# utilities/Fun_2_TLP_EM.py
def Fun_2_TLP_EM(A2_long, psi_k, psi_2, pen, tau):
    """
    返回一个闭包 loglike(x)，对应 MATLAB: f = @loglike
    计算加上 Truncated L1 Penalty (TLP) 的逻辑似然目标。

    参数
    ----
    A2_long : array-like, shape (K2+1, N)
        A2 的长格式矩阵（含截距列），每列为一个观测。
        MATLAB 中的 x * A2_long' 相当于 Python 的 x @ A2_long.T
    psi_k : array-like, shape (1, N)
        与 A2_long 同长度的向量，用于 eta * psi_k'
    psi_2 : array-like, shape (1, N)
        与 A2_long 同长度的向量，用于 log(exp(eta)+1) * psi_2
    pen : float
        惩罚系数 λ。
    tau : float
        截断阈值 τ。

    返回
    ----
    loglike : callable
        接受参数向量 x (长度 K2+1)，返回目标函数值：
        ll = penalty - (eta·psi_k' - log(exp(eta)+1)·psi_2)
    """
    A2_long = np.asarray(A2_long, dtype=float)
    psi_k = np.asarray(psi_k, dtype=float).reshape(1, -1)
    psi_2 = np.asarray(psi_2, dtype=float).reshape(1, -1)

    def loglike(x):
        """
        x : array-like, shape (K2+1,)
            参数向量（含截距）
        返回
        ----
        ll : float
            penalized objective = TLP penalty - logistic-likelihood part
        """
        x = np.asarray(x, dtype=float)
        # 惩罚项
        penalty = pen * TLP(x, tau)

        # eta = x * A2_long'
        eta = x @ A2_long.T  # shape (1, N) or (N,)
        eta = eta.reshape(-1)

        # obj = eta * psi_k' - log(exp(eta)+1) * psi_2;
        # 在 Python 中相当于 sum(eta * psi_k) - sum(log(exp(eta)+1) * psi_2)
        obj = np.sum(eta * psi_k) - np.sum(np.log1p(np.exp(eta)) * psi_2)

        ll = penalty - obj
        return float(ll)

    return loglike
