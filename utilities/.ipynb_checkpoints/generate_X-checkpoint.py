# generate_X_bernoulli.py; generate_X_normal.py; generate_X_poisson.py

# utilities/generate_X_bernoulli.py
import numpy as np
from scipy.special import expit  # logistic sigmoid

def generate_X_bernoulli(N, prop_true, B1, B2):
    """
    Generate binary data according to a hierarchical Bernoulli model.
    Equivalent to Matlab generate_X_bernoulli.m

    Parameters
    ----------
    N : int
        Number of samples.
    prop_true : array_like
        Probabilities for generating A2 (length K2).
    B1 : np.ndarray
        Coefficient matrix for generating X (shape: K1 x (1+K1_from_A1)).
    B2 : np.ndarray
        Coefficient matrix for generating A1 (shape: K1_from_A1 x (1+K2)).
    
    Returns
    -------
    X : np.ndarray
        Generated binary data (N x number_of_columns_in_B1).
    A1 : np.ndarray
        Intermediate latent binary variables (N x B2.shape[0]).
    A2 : np.ndarray
        Bottom latent binary variables (N x len(prop_true)).
    """

    prop_true = np.asarray(prop_true)
    K2 = prop_true.shape[0]

    # --- Generate A2 ---
    A2 = np.zeros((N, K2))
    for k in range(K2):
        A2[:, k] = np.random.binomial(1, prop_true[k], size=N)

    # --- Generate A1 ---
    logits_A1 = np.dot(np.column_stack((np.ones(N), A2)), B2.T)
    probs_A1 = expit(logits_A1)
    A1 = np.random.binomial(1, probs_A1)

    # --- Generate X ---
    logits_X = np.dot(np.column_stack((np.ones(N), A1)), B1.T)
    probs_X = expit(logits_X)
    X = np.random.binomial(1, probs_X)

    return X, A1, A2

# utilities/generate_X_normal.py

def generate_X_normal(N, prop_true, B1, B2, gamma):
    """
    Generate data where latent binary variables influence Gaussian observations.
    Equivalent to Matlab generate_X_normal.m.

    Parameters
    ----------
    N : int
        Number of samples.
    prop_true : array_like
        Probabilities for generating A2 (length K2).
    B1 : np.ndarray
        Coefficient matrix for X generation (shape: p x (1+K1)).
    B2 : np.ndarray
        Coefficient matrix for A1 generation (shape: K1 x (1+K2)).
    gamma : array_like
        Variances for each Gaussian variable (length p).

    Returns
    -------
    X : np.ndarray
        Gaussian observations (N x p).
    A1 : np.ndarray
        Latent binary matrix (N x K1).
    A2 : np.ndarray
        Latent binary matrix (N x K2).
    """

    prop_true = np.asarray(prop_true)
    K2 = prop_true.shape[0]

    # --- Generate A2 ---
    A2 = np.zeros((N, K2))
    for k in range(K2):
        A2[:, k] = np.random.binomial(1, prop_true[k], size=N)

    # --- Generate A1 ---
    logits_A1 = np.dot(np.column_stack((np.ones(N), A2)), B2.T)
    probs_A1 = expit(logits_A1)
    ## MARK: chop
    # probs_A1 = np.clip(expit(logits_A1), 1e-8, 1 - 1e-8)
    A1 = np.random.binomial(1, probs_A1)

    # --- Generate X ---
    mean_X = np.dot(np.column_stack((np.ones(N), A1)), B1.T)
    std_X = np.sqrt(np.asarray(gamma)).reshape(1, -1)  # ensure shape (1, p)
    X = np.random.normal(loc=mean_X, scale=std_X, size=mean_X.shape)

    return X, A1, A2

# utilities/generate_X_poisson.py

def generate_X_poisson(N, prop_true, B1, B2):
    """
    Generate count data according to a hierarchical Bernoulli–Poisson model.
    Equivalent to Matlab generate_X_poisson.m.

    Parameters
    ----------
    N : int
        Number of samples.
    prop_true : array_like
        Probabilities for generating A2 (length K2).
    B1 : np.ndarray
        Coefficient matrix for Poisson rate generation (shape: p x (1+K1)).
    B2 : np.ndarray
        Coefficient matrix for A1 generation (shape: K1 x (1+K2)).

    Returns
    -------
    X : np.ndarray
        Poisson-distributed data (N x p).
    A1 : np.ndarray
        Latent binary variables (N x K1).
    A2 : np.ndarray
        Latent binary variables (N x K2).
    """

    prop_true = np.asarray(prop_true)
    K2 = prop_true.shape[0]

    # --- Generate A2 ---
    A2 = np.zeros((N, K2))
    for k in range(K2):
        A2[:, k] = np.random.binomial(1, prop_true[k], size=N)

    # --- Generate A1 ---
    logits_A1 = np.dot(np.column_stack((np.ones(N), A2)), B2.T)
    probs_A1 = expit(logits_A1)
    A1 = np.random.binomial(1, probs_A1)

    # --- Generate X ---
    # Equivalent to Matlab: poissrnd(exp([ones(N,1), A1] * B1'))
    lam = np.exp(np.dot(np.column_stack((np.ones(N), A1)), B1.T))
    X = np.random.poisson(lam)

    return X, A1, A2