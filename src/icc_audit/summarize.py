import json, glob, pandas as pd, numpy as np
R = pd.DataFrame([json.load(open(f)) for f in glob.glob('sim_out/*.json')])
R['n'] = R.nsim
rows = []
for _, r in R.iterrows():
    for sc in ['split', 'cluster', 'two_level']:
        for q, lab in [('r', 'route ICC'), ('t', 'retraining ICC'), ('d', 'difference')]:
            cov = r[f'{sc}_{q}_cov']; rows.append(dict(dataset=r.dataset, route=r.route, scenario=r.scenario, target_route=r.target_route,
                 target_retrain=r.target_retrain, bootstrap=sc, quantity=lab, coverage=cov, mc_se=np.sqrt(cov * (1 - cov) / r.n),
                 width=r[f'{sc}_{q}_w'], bias={'r': r.bias_route, 't': r.bias_retrain, 'd': r.bias_diff}[q]))
L = pd.DataFrame(rows); L.to_csv('S8_coverage_long.csv', index=False)
R.to_csv('S8_coverage_raw.csv', index=False)
def cls(c): return 'adequate' if c >= .925 else ('warning' if c >= .90 else 'not validated')
L['class'] = L.coverage.map(cls)
print('jobs', len(R))
print(L.groupby(['bootstrap', 'quantity']).coverage.agg(['min', 'median', 'max']).round(3))
print(L.groupby(['bootstrap', 'quantity', 'class']).size().unstack(fill_value=0))
print('max |bias| route/retrain/diff:', R.bias_route.abs().max().round(4), R.bias_retrain.abs().max().round(4), R.bias_diff.abs().max().round(4))
print(L[L['class'] != 'adequate'].sort_values('coverage').head(30).round(3).to_string())
print(R[['dataset','route','scenario','truth_route','truth_route_se','truth_retrain']].round(3).sort_values(['dataset','route','scenario']).head(8).to_string())
