import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from common import *
def mats(D, miss, exact=False, S=None):
    S = design(D) if S is None else S
    e = irls(S, miss) if exact else LogisticRegression(C=100, max_iter=3000).fit(S, miss).predict_proba(S)[:, 1]
    inst = pd.Index(D.row.unique()); ii = inst.get_indexer(D.row); spl = sorted(D.split.unique()); jj = pd.Index(spl).get_indexer(D.split)
    R = np.zeros((len(inst), len(spl))); N = np.zeros_like(R); M = np.zeros_like(R)
    R[ii, jj] = miss - e; N[ii, jj] = 1; M[ii, jj] = miss
    return R, N, M, e, inst
def icc_w(R, N, M, W=None, V=None, norm='p'):
    """W: splits x B multiplicities, V: instances x B multiplicities (None = 1). Returns array of B estimates."""
    n, s = R.shape
    W = np.ones((s, 1)) if W is None else W
    V = np.ones((n, W.shape[1])) if V is None else V
    A = (R @ W) ** 2 - (R ** 2) @ (W ** 2)
    Dn = (N @ W) ** 2 - N @ (W ** 2)
    num = (V * A).sum(0) / (V * Dn).sum(0)
    if norm == 'p':
        p = (V * (M @ W)).sum(0) / (V * (N @ W)).sum(0); return num / (p * (1 - p))
    if norm == 'r2':
        return num / ((V * ((R ** 2) @ W)).sum(0) / (V * (N @ W)).sum(0))
def icc_equal_inst(R, N, M):
    n_i = N.sum(1); k = n_i >= 2
    a = ((R.sum(1)) ** 2 - (R ** 2).sum(1))[k] / (n_i[k] * (n_i[k] - 1))
    p = M.sum() / N.sum(); return a.mean() / (p * (1 - p))
def icc_anova(R, N):
    n_i = N.sum(1); k = n_i >= 2; R = R[k]; N = N[k]; n_i = n_i[k]
    Ntot = n_i.sum(); K = len(n_i); mi = R.sum(1) / n_i; g = R.sum() / Ntot
    msb = (n_i * (mi - g) ** 2).sum() / (K - 1); msw = (((R - mi[:, None]) * N) ** 2).sum() / (Ntot - K)
    n0 = (Ntot - (n_i ** 2).sum() / Ntot) / (K - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)
def split_W(rng, B, s=30):
    return np.stack([np.bincount(rng.integers(0, s, s), minlength=s) for _ in range(B)], 1).astype(float)
def cluster_V(rng, B, clusters):
    """clusters: array of cluster codes per instance (0..C-1)."""
    C = clusters.max() + 1
    mult = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(B)], 1).astype(float)
    return mult[clusters]
