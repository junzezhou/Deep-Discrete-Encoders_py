# binary.py; drchrnd.py; logistic.py; logit.py; nchoosek_prac.py;
# nonlcon.py; thres.py; TLP.py

# utilities/binary.py
import numpy as np
def binary(x, k=None):
    """
    Matlab: r = binary(x, k)

    Parameters
    ----------
    x : list[int] or np.ndarray
        Vector of positive integers
    k : int, optional
        Length of output binary vector. If None, it is inferred.

    Returns
    -------
    r : np.ndarray
        2D array, each row is the binary representation of one integer in x.
    """
    x = np.asarray(x).reshape(-1)
    if k is None:
        k = int(np.max(np.floor(np.log2(np.maximum(x, 1)))) + 1)

    return np.array([list(map(int, np.binary_repr(val, width=k))) for val in x])

# utilities/drchrnd.py
from scipy.stats import gamma

def drchrnd(a, n):
    """
    Sample from a Dirichlet distribution, equivalent to Matlab drchrnd(a, n).

    Parameters
    ----------
    a : array_like
        Concentration parameters of the Dirichlet (length p).
    n : int
        Number of samples.

    Returns
    -------
    r : np.ndarray
        Array of shape (n, p), where each row is a Dirichlet sample.
    """
    a = np.asarray(a)
    p = len(a)

    # sample from Gamma(shape=a, scale=1)
    r = gamma.rvs(a, scale=1, size=(n, p))

    # normalize each row to sum to 1
    r = r / r.sum(axis=1, keepdims=True)

    return r

# utilities/logistic.py
def logistic(x):
    """
    Logistic sigmoid function.
    Equivalent to Matlab logistic.m

    Parameters
    ----------
    x : array_like
        Input value(s), can be scalar or ndarray.

    Returns
    -------
    y : np.ndarray
        Output of logistic(x) = 1 / (1 + exp(-x))
    """
    x = np.asarray(x)
    return 1.0 / (1.0 + np.exp(-x))

# utilities/logit.py
def logit(x):
    """
    Logit (inverse logistic) function.
    Equivalent to Matlab logit.m

    Parameters
    ----------
    x : array_like
        Input probabilities in (0, 1), can be scalar or ndarray.

    Returns
    -------
    y : np.ndarray
        Output of log(x / (1 - x))
    """
    x = np.asarray(x)
    # 防止数值溢出，在边界处做截断
    eps = np.finfo(float).eps
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))

# utilities/nchoosek_prac.py
def nchoosek_prac(n, k):
    """
    Compute the binomial coefficient C(n, k) using logarithmic formulation.
    Equivalent to Matlab nchoosek_prac.m

    Parameters
    ----------
    n : int
        Total number of items.
    k : int
        Number of selected items.

    Returns
    -------
    y : float
        Binomial coefficient (n choose k)
    """
    n = int(n)
    k = int(k)

    if k < 0 or k > n:
        return 0.0
    if k == 0 or k == n:
        return 1.0

    # 使用 log(gamma) 避免溢出，也可直接仿照原始公式实现：
    # y = exp(sum(log((n-k+1):n)) - sum(log(1:k)))
    num = np.arange(n - k + 1, n + 1)
    den = np.arange(1, k + 1)
    y = np.exp(np.sum(np.log(num)) - np.sum(np.log(den)))
    return y

# utilities/nonlcon.py
def nonlcon(x):
    """
    Nonlinear constraint placeholder (no constraints).
    Equivalent to Matlab nonlcon.m

    Parameters
    ----------
    x : array_like
        Input variable(s).

    Returns
    -------
    c : np.ndarray
        Inequality constraints (empty).
    ceq : np.ndarray
        Equality constraints (empty).
    """
    c = np.array([])
    ceq = np.array([])
    return c, ceq

# utilities/thres.py

def thres(X, tau):
    """
    Apply hard thresholding to elements of X.
    Equivalent to Matlab thres.m

    Parameters
    ----------
    X : array_like
        Input array (can be scalar, vector, or matrix).
    tau : float
        Threshold value. Elements with |X| < tau will be set to 0.

    Returns
    -------
    X_th : np.ndarray
        Thresholded array with small values set to zero.
    """
    X = np.asarray(X, dtype=float)
    X_th = X.copy()
    X_th[np.abs(X) < tau] = 0
    return X_th

# utilities/TLP.py
def TLP(x, tau):
    """
    Truncated L1 penalty (TLP).
    Equivalent to Matlab TLP.m

    Parameters
    ----------
    x : array_like
        Input array.
    tau : float
        Truncation threshold (tau > 0).

    Returns
    -------
    res : float
        Sum of min(|x|, tau) over all elements.
    """
    if tau <= 0:
        raise ValueError("tau must be positive.")
    x = np.asarray(x, dtype=float)
    res = np.sum(np.minimum(np.abs(x), tau))
    return res
