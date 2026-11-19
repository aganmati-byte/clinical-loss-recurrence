import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

def residual_matrix(D, miss, adj_col, splits):
    """Residual (miss - expected) per instance x split; expected from a spline of the margin + split effects."""
    mg = D[adj_col].to_numpy(float); z = (mg - mg.mean()) / (mg.std() + 1e-12)
    S = np.column_stack([SplineTransformer(n_knots=6, degree=3).fit_transform(z.reshape(-1, 1)),
                         pd.get_dummies(D.split.astype(str), drop_first=True).to_numpy(float)])
    e = LogisticRegression(C=100, max_iter=3000).fit(S, miss).predict_proba(S)[:, 1]
    inst = pd.Index(D.row.unique()); ii = inst.get_indexer(D.row); jj = pd.Index(splits).get_indexer(D.split)
    R = np.zeros((len(inst), len(splits))); N = np.zeros_like(R); M = np.zeros_like(R)
    R[ii, jj] = miss - e; N[ii, jj] = 1; M[ii, jj] = miss
    return R, N, M

def icc_cross(R, N, M, w=None):
    """Within-instance correlation of residual misses, using ONLY pairs of observations from DIFFERENT original splits.
    w = bootstrap multiplicity of each original split (copies of the same split never form a pair)."""
    w = np.ones(R.shape[1]) if w is None else w
    num = ((R @ w) ** 2 - (R ** 2) @ (w ** 2)).sum()
    den = ((N @ w) ** 2 - N @ (w ** 2)).sum()
    p = (M @ w).sum() / (N @ w).sum()
    return (num / den) / (p * (1 - p)) if den > 0 else np.nan

if __name__ == '__main__':   # null check: independent misses, no instance effect -> ~0, also under the split bootstrap
    rng = np.random.default_rng(0); n_inst, n_spl = 1500, 30
    rows = [(i, s) for i in range(n_inst) for s in range(n_spl) if rng.random() < 0.18]
    D = pd.DataFrame(rows, columns=['row', 'split']); D['margin'] = rng.normal(size=len(D))
    for true_tau in [0.0, 0.2]:
        u = rng.normal(0, 1, n_inst) * true_tau * 3
        p = 1 / (1 + np.exp(-(-1.8 - 0.8 * D.margin + u[D.row])))
        miss = (rng.random(len(D)) < p).astype(int)
        R, N, M = residual_matrix(D, miss, 'margin', list(range(n_spl)))
        est = icc_cross(R, N, M)
        bt = [icc_cross(R, N, M, np.bincount(rng.integers(0, n_spl, n_spl), minlength=n_spl).astype(float)) for _ in range(500)]
        print(f'instance effect sd={true_tau*3:.1f}: estimate {est:+.4f} | bootstrap median {np.median(bt):+.4f} [{np.quantile(bt,.025):+.4f}, {np.quantile(bt,.975):+.4f}]')
