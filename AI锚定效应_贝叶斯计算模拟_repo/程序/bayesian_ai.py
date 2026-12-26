"""Numerically stable exact Bayesian binary-state inference; all probabilities in [0,1]."""
import numpy as np

def logit(p):
    p = np.asarray(p, dtype=float)
    if np.any((p <= 0) | (p >= 1)):
        raise ValueError("prior must be strictly between zero and one")
    return np.log(p) - np.log1p(-p)

def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0.0, -x))

def log_likelihood_ratio(k, n, p_a=0.6, p_b=0.4):
    k, n = np.asarray(k), np.asarray(n)
    if np.any((n < 0) | (k < 0) | (k > n) | (n != np.floor(n)) | (k != np.floor(k))):
        raise ValueError("invalid counts")
    if not 0 < p_a < 1 or not 0 < p_b < 1:
        raise ValueError("invalid likelihood")
    return k*np.log(p_a/p_b) + (n-k)*np.log((1-p_a)/(1-p_b))

def posterior(k, n, prior=0.5, p_a=0.6, p_b=0.4):
    return sigmoid(logit(prior)+log_likelihood_ratio(k,n,p_a,p_b))

def ai_posterior(k, n, anchor, prior_weight, true_prior=0.5, p_a=0.6, p_b=0.4):
    """Interpolate in log odds; >1 exaggerates anchor, 0 ignores anchor.
    Reference prior in this study is 0.5. Prior weight is a model manipulation.
    """
    if prior_weight < 0:
        raise ValueError("negative prior_weight")
    prior_log_odds = logit(true_prior)+prior_weight*(logit(anchor)-logit(true_prior))
    return sigmoid(prior_log_odds+log_likelihood_ratio(k,n,p_a,p_b))
