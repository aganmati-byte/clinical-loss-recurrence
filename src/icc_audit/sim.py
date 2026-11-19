import numpy as np, pandas as pd, sys, os, json, time
from est import *
OUTD = 'sim_out'; os.makedirs(OUTD, exist_ok=True)
NSIM = int(os.environ.get('NSIM', 1000)); B = 500
SCEN = [(0.0, 0.0), (0.05, 0.05), (0.20, 0.05), (0.50, 0.05)]
RT = ['thin16', 'shallower', 'feat4', 'logistic']
pg, _ = diabetes_groups()
def setup(ds):
    D = load(ds); S = design(D); inst = pd.Index(D.row.unique()); ii = inst.get_indexer(D.row)
    spl = sorted(D.split.unique()); jj = pd.Index(spl).get_indexer(D.split)
    clu = pd.Series(pg[inst.to_numpy()] if ds == 'diabetes_130' else inst.to_numpy()).astype('category').cat.codes.to_numpy()
    base = {r: np.log((e := irls(S, (D[c] == 0).to_numpy(int)).clip(1e-6, 1 - 1e-6)) / (1 - e)) for r, c in ROUTES.items()}
    return dict(D=D, S=S, ii=ii, jj=jj, ninst=len(inst), nspl=len(spl), clu=clu, base=base)
def est_from(miss, S, ii, jj, ninst, nspl):
    e = irls(S, miss); R = np.zeros((ninst, nspl)); N = np.zeros_like(R); M = np.zeros_like(R)
    R[ii, jj] = miss - e; N[ii, jj] = 1; M[ii, jj] = miss; return R, N, M
def truth(ctx, arm, tau, rng, mult):
    ii0, n0 = ctx['ii'], ctx['ninst']
    pick = rng.integers(0, n0, n0 * mult)                     # resampled instances with their cells
    order = np.argsort(ii0, kind='stable'); starts = np.searchsorted(ii0[order], np.arange(n0)); cnt = np.bincount(ii0, minlength=n0)
    rows = np.concatenate([order[starts[p]:starts[p] + cnt[p]] for p in pick])
    newi = np.repeat(np.arange(len(pick)), cnt[pick])
    b = rng.normal(0, tau, len(pick))[newi] if tau > 0 else 0
    eta = ctx['base'][arm][rows] + b; miss = (rng.random(len(rows)) < 1 / (1 + np.exp(-eta))).astype(int)
    R, N, M = est_from(miss, ctx['S'][rows], newi, ctx['jj'][rows], len(pick), ctx['nspl'])
    return icc_w(R, N, M)[0]
def calibrate(ctx, arm, target, rng):
    if target == 0: return 0.0
    lo, hi = 0.0, 6.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if truth(ctx, arm, mid, rng, 20) < target: lo = mid
        else: hi = mid
    return (lo + hi) / 2
def run(ds, route, si):
    f = f'{OUTD}/{ds}_{route}_s{si}.json'
    if os.path.exists(f): return
    ctx = setup(ds); rng = np.random.default_rng(20261120 + 1000 * DATASETS.index(ds) + 10 * RT.index(route) + si)
    t_r, t_t = SCEN[si]
    tau_r = calibrate(ctx, route, t_r, rng); tau_t = calibrate(ctx, 'retrain', t_t, rng)
    tr = [truth(ctx, route, tau_r, rng, 50) for _ in range(3)]; tt = [truth(ctx, 'retrain', tau_t, rng, 50) for _ in range(3)]
    T_r, T_t = float(np.mean(tr)), float(np.mean(tt)); se_r, se_t = float(np.std(tr, ddof=1) / np.sqrt(3)), float(np.std(tt, ddof=1) / np.sqrt(3))
    ii, jj, n, s, S, C = ctx['ii'], ctx['jj'], ctx['ninst'], ctx['nspl'], ctx['S'], ctx['clu'].max() + 1
    cov = {k: [] for k in ['split', 'cluster', 'two_level']}; res = []
    t0 = time.time()
    for k in range(NSIM):
        z = rng.normal(size=(2, n)); br = tau_r * z[0]; bt = tau_t * (0.5 * z[0] + np.sqrt(0.75) * z[1])
        mr = (rng.random(len(ii)) < 1 / (1 + np.exp(-(ctx['base'][route] + br[ii])))).astype(int)
        mt = (rng.random(len(ii)) < 1 / (1 + np.exp(-(ctx['base']['retrain'] + bt[ii])))).astype(int)
        A = est_from(mr, S, ii, jj, n, s); Bt = est_from(mt, S, ii, jj, n, s)
        er, et = icc_w(*A)[0], icc_w(*Bt)[0]
        W = rng.multinomial(s, np.full(s, 1 / s), size=B).T.astype(float)
        Vc = rng.multinomial(C, np.full(C, 1 / C), size=B).T.astype(float)[ctx['clu']]
        W2 = rng.multinomial(s, np.full(s, 1 / s), size=B).T.astype(float)
        Vc2 = rng.multinomial(C, np.full(C, 1 / C), size=B).T.astype(float)[ctx['clu']]
        row = dict(est_r=er, est_t=et)
        for sc, (Ws, Vs) in {'split': (W, None), 'cluster': (np.ones((s, B)), Vc), 'two_level': (W2, Vc2)}.items():
            a = icc_w(*A, Ws, Vs); b = icc_w(*Bt, Ws, Vs); d = a - b
            for nm, arr, tv in [('r', a, T_r), ('t', b, T_t), ('d', d, T_r - T_t)]:
                lo, hi = np.quantile(arr, [.025, .975]); row[f'{sc}_{nm}_cov'] = bool(lo <= tv <= hi); row[f'{sc}_{nm}_w'] = hi - lo
        res.append(row)
    R_ = pd.DataFrame(res)
    out = dict(dataset=ds, route=route, scenario=si, target_route=t_r, target_retrain=t_t, tau_route=tau_r, tau_retrain=tau_t,
               truth_route=T_r, truth_route_se=se_r, truth_retrain=T_t, truth_retrain_se=se_t, nsim=NSIM, secs=time.time() - t0,
               bias_route=float(R_.est_r.mean() - T_r), bias_retrain=float(R_.est_t.mean() - T_t),
               bias_diff=float((R_.est_r - R_.est_t).mean() - (T_r - T_t)))
    for c in R_.columns:
        if c.endswith('_cov') or c.endswith('_w'): out[c] = float(R_[c].mean())
    json.dump(out, open(f, 'w'), indent=1)
if __name__ == '__main__':
    jobs = [(ds, r, si) for ds in DATASETS for r in RT for si in range(len(SCEN))]
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    for j in jobs[part::nparts]: run(*j); print('done', j, flush=True)
