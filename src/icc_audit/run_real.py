import numpy as np, pandas as pd, json
from scipy.stats import norm
from est import *
rng = np.random.default_rng(20261119); B = 1000
pg, _ = diabetes_groups()
rows = []; strata = []
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
for ds in DATASETS:
    D = load(ds); S = design(D)
    M_ = {r: mats(D, (D[c] == 0).to_numpy(int), S=S) for r, c in ROUTES.items()}
    MX = {r: mats(D, (D[c] == 0).to_numpy(int), exact=True, S=S) for r, c in ROUTES.items()}
    inst = M_['retrain'][4]
    clu = pd.Series(pg[inst.to_numpy()] if ds == 'diabetes_130' else inst.to_numpy()).astype('category').cat.codes.to_numpy()
    W = split_W(rng, B); V = cluster_V(rng, B, clu); W2 = split_W(rng, B); V2 = cluster_V(rng, B, clu)
    schemes = {'split': (W, None), 'cluster': (None, V), 'two_level': (W2, V2)}
    for r in ROUTES:
        R, N, M, e, _ = M_[r]; Rr, Nr, Mr, _, _ = M_['retrain']; RX, NX, MXm, _, _ = MX[r]; RXr, NXr, MXr, _, _ = MX['retrain']
        rec = dict(dataset=ds, route=r, n_inst_pairs=int((N.sum(1) >= 2).sum()),
                   B1=icc_w(R, N, M)[0], B1_exact=icc_w(RX, NX, MXm)[0], B2=icc_w(R, N, M, norm='r2')[0], B3=icc_anova(R, N),
                   D_equal=icc_equal_inst(R, N, M))
        for est_name, f in [('B1', lambda R_, N_, M_, W_, V_: icc_w(R_, N_, M_, W_, V_)),
                            ('B2', lambda R_, N_, M_, W_, V_: icc_w(R_, N_, M_, W_, V_, norm='r2'))]:
            for sc, (Ws, Vs) in schemes.items():
                if est_name == 'B2' and sc != 'split': continue
                Wb = Ws if Ws is not None else np.ones((R.shape[1], B))
                br = f(R, N, M, Wb, Vs); bt = f(Rr, Nr, Mr, Wb, Vs)
                rec[f'{est_name}_{sc}_lo'], rec[f'{est_name}_{sc}_hi'] = np.quantile(br, [.025, .975])
                if r != 'retrain':
                    d = br - bt; rec[f'{est_name}_{sc}_diff_lo'], rec[f'{est_name}_{sc}_diff_hi'] = np.quantile(d, [.025, .975])
                    rec[f'{est_name}_{sc}_diff_se'] = d.std(ddof=1)
        # B1-exact split bootstrap
        bx = icc_w(RX, NX, MXm, W); btx = icc_w(RXr, NXr, MXr, W)
        rec['B1_exact_split_diff_se'] = (bx - btx).std(ddof=1)
        # D: strata
        n_i = N.sum(1)
        for lab, k in [('2-3', (n_i >= 2) & (n_i <= 3)), ('4-6', (n_i >= 4) & (n_i <= 6)), ('>=7', n_i >= 7)]:
            # keep stratum instances; p from stratum
            krr = k  # same instances index for retrain (same D)
            v = icc_w(R[k], N[k], M[k])[0]; vr = icc_w(Rr[krr], Nr[krr], Mr[krr])[0]
            bs = icc_w(R[k], N[k], M[k], W) - icc_w(Rr[krr], Nr[krr], Mr[krr], W)
            strata.append(dict(dataset=ds, route=r, stratum=lab, n_inst=int(k.sum()), icc=v, diff_vs_retrain=v - vr,
                               diff_lo=np.quantile(bs, .025), diff_hi=np.quantile(bs, .975)))
        rows.append(rec)
    print(ds, 'done', flush=True)
T = pd.DataFrame(rows)
# contrasts vs retraining for the 12 tests, several estimators
ret = T[T.route == 'retrain'].set_index('dataset')
for col in ['B1', 'B1_exact', 'B2', 'B3', 'D_equal']:
    T[f'{col}_diff'] = T[col] - T.dataset.map(ret[col])
C12 = T[T.route.isin(['shallower', 'feat4', 'logistic'])].copy()
for col, se in [('B1', 'B1_split_diff_se'), ('B1_cluster', 'B1_cluster_diff_se'), ('B1_two_level', 'B1_two_level_diff_se'),
                ('B1_exact', 'B1_exact_split_diff_se'), ('B2', 'B2_split_diff_se')]:
    base = 'B1' if col.startswith('B1_') and col != 'B1_exact' else col
    z = C12[f'{base}_diff'] / C12[se]; C12[f'p_holm_{col}'] = holm(2 * norm.sf(np.abs(z)))
T.to_csv('S8_real_by_route.csv', index=False); C12.to_csv('S8_real_contrasts.csv', index=False); pd.DataFrame(strata).to_csv('S8_real_strata.csv', index=False)
print('saved')
