"""Metrics and exact binomial enumeration independent of simulated labels."""
import math
import numpy as np
from bayesian_ai import ai_posterior, posterior
from cognitive_model import cognitive_posterior

MODELS = ("cognitive","neutral_AI","anchored_AI")
def common(p):
    return dict(true_prior=p["true_prior_A"],p_a=p["red_given_A"],p_b=p["red_given_B"])
def predictions(k,n,p,alpha=None,beta=None,prior_weight=None):
    a,b=p["anchors"]; kw=common(p)
    alpha=p["cognitive_alpha"] if alpha is None else alpha
    beta=p["cognitive_beta"] if beta is None else beta
    weight=p["anchored_prior_weight"] if prior_weight is None else prior_weight
    return {
        "cognitive":np.stack([cognitive_posterior(k,n,x,alpha,beta,**kw) for x in (a,b)],axis=-1),
        "neutral_AI":np.stack([ai_posterior(k,n,x,p["neutral_prior_weight"],**kw) for x in (a,b)],axis=-1),
        "anchored_AI":np.stack([ai_posterior(k,n,x,weight,**kw) for x in (a,b)],axis=-1)
    }
def nominal(k,n,p):
    return posterior(k,n,p["true_prior_A"],p["red_given_A"],p["red_given_B"])
def gap(pred):
    return 100*(pred[:,1]-pred[:,0])
def mean_se(v):
    v=np.asarray(v); return float(v.mean()), float(v.std(ddof=1)/np.sqrt(len(v)))
def mc_summary(n,truth,k,p):
    pp=predictions(k,n,p); ref=nominal(k,n,p); rows=[]
    for m,pred in pp.items():
        g,se=mean_se(gap(pred))
        brier=np.mean((pred-truth[:,None])**2,axis=1)
        mae=100*np.mean(np.abs(pred-ref[:,None]),axis=1)
        contrast,contrast_se=mean_se(gap(pred)-gap(pp["cognitive"]))
        rows.append(dict(n=n,model=m,episodes=len(truth),mean_low_pct=100*pred[:,0].mean(),
                         mean_high_pct=100*pred[:,1].mean(),gap_pp=g,gap_mc_se=se,
                         gap_delta_vs_cognitive_pp=contrast,delta_mc_se=contrast_se,
                         brier=float(brier.mean()),mae_to_objective_pp=float(mae.mean())))
    return rows,pp,ref
def exact_weights(n,p):
    k=np.arange(n+1)
    def mass(prob):
        return np.array([math.comb(n,int(i))*prob**int(i)*(1-prob)**(n-int(i)) for i in k])
    joint_a=p["true_prior_A"]*mass(p["red_given_A"])
    joint_b=(1-p["true_prior_A"])*mass(p["red_given_B"])
    w=joint_a+joint_b
    assert np.isclose(w.sum(),1)
    return k,w,joint_a/w
def exact_summary(n,p,alpha=None,beta=None,prior_weight=None):
    k,w,ref=exact_weights(n,p)
    pp=predictions(k,n,p,alpha,beta,prior_weight)
    result=[]
    for m,pred in pp.items():
        g=float(w@gap(pred))
        brier=ref[:,None]*(1-pred)**2+(1-ref[:,None])*pred**2
        result.append(dict(n=n,model=m,gap_pp=g,brier=float(w@brier.mean(axis=1)),
                           mae_to_objective_pp=float(w@(100*np.abs(pred-ref[:,None]).mean(axis=1)))))
    return result
