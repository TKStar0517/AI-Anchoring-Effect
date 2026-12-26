"""Illustrative cognitive mechanism, not fitted to real participants."""
from bayesian_ai import logit, sigmoid, log_likelihood_ratio

def cognitive_posterior(k, n, anchor, alpha=0.5, beta=0.5, true_prior=0.5, p_a=0.6, p_b=0.4):
    if alpha < 0 or beta < 0:
        raise ValueError("weights must be nonnegative")
    return sigmoid(logit(true_prior)+alpha*(logit(anchor)-logit(true_prior))
                   +beta*log_likelihood_ratio(k,n,p_a,p_b))
