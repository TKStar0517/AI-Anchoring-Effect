"""Generate paired synthetic tasks with hidden source and observed binomial count."""
import numpy as np

def generate_tasks(params, seed=None):
    rng = np.random.default_rng(params["seed"] if seed is None else seed)
    for n in params["sample_sizes"]:
        truth = rng.binomial(1,params["true_prior_A"],size=params["episodes_per_n"])
        p = np.where(truth==1,params["red_given_A"],params["red_given_B"])
        k = rng.binomial(n,p)
        yield n, truth, k
