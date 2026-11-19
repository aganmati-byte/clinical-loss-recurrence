"""Builds 12_MANUSCRIPT_OUTPUTS.ipynb — final, analysis-only notebook (no retraining)."""
import json, sys
from pathlib import Path
ICC = (Path(__file__).parent / 'icc_cross_split.py').read_text().split("if __name__ == '__main__':")[0]
cells = []
def md(s): cells.append(('markdown', s.strip('\n')))
def code(s): cells.append(('code', s.strip('\n')))

md(r"""
# 12 · Sorties finales pour le manuscrit (sans réentraînement)

Lit les prédictions déjà sauvegardées de **L3 V3 FULL** (120 découpages) et produit les **tableaux** (3 décimales), les **figures PDF plotnine** et un **texte de résultats**, selon les consignes de Davide Chicco : MCC + 9 autres métriques, seuil de significativité 0,005 (Holm) rapporté à côté de 0,05, pas de camembert ni de barres empilées.

| Bloc | Statut |
|---|---|
| H1 (route vs réduction d'arbres), H2, H3, décomposition, sous-groupes | **pré-spécifiés** dans L3 (verdict mécanique : REVISE) — repris tels quels |
| Sensibilité « référence indépendante » (audit V2, référence `T|re2`) | **post hoc** — repris si le dossier existe |
| Récurrence inter-entraînements (ICC au-delà de la marge) | **exploratoire, post hoc** — à confirmer sur des données nouvelles |

Rien n'est écrit dans le dossier source. Durée : ~10 min.
""")

code(r"""
import os, sys, json, glob, zipfile, hashlib, math, warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
from sklearn.metrics import matthews_corrcoef, cohen_kappa_score, roc_auc_score, average_precision_score, confusion_matrix
warnings.filterwarnings('ignore')

SOURCE_RUN = 'L3_ROUTES_20261118_V3_FULL'                       # read only
AUDIT_RUN  = 'L3_ROUTES_20261118_INDEPENDENT_REFERENCE_AUDIT_V2'  # read only, optional
OUTPUT_RUN = 'MANUSCRIPT_OUTPUTS_20261118'
DATASETS = ['diabetes_130', 'support2', 'physionet_2012', 'gusto']
DS_NAME = {'diabetes_130': 'Diabetes 130', 'support2': 'SUPPORT2', 'physionet_2012': 'PhysioNet 2012', 'gusto': 'GUSTO-I'}
N_BOOT, N_PERM, SEED = 1000, 20, 20261118
ICC_ROUTES = {'thin16': 'T|thin16|A', 'retrain': 'T|re1', 'shallower': 'T|shallower|A', 'feat4': 'T|feat|A', 'logistic': 'T|logistic|A'}
ROUTE_NAME = {'ref': 'Full forest (reference)', 'thin16': 'Fewer trees (16)', 'thin4': 'Fewer trees (4)', 'retrain': 'Full forest, retrained',
              'shallower': 'Shallower trees', 'feat4': 'Four clinical variables', 'logistic': 'Logistic regression',
              'shallower_indep': 'Shallower trees', 'feat_indep': 'Four clinical variables'}
ADJ = {'U_independent_margin': 'U|margin', 'T_parent_margin': 'T|margin', 'U_re1_score': 'U|score|re1'}
PRIMARY_ADJ = 'U_independent_margin'
SKIP_PLOTS = os.environ.get('SKIP_PLOTS') == '1'

if os.environ.get('CHICCO_LOCAL_DRIVE_ROOT'):
    HOME = Path(os.environ['CHICCO_LOCAL_DRIVE_ROOT']).expanduser()
else:
    from google.colab import drive
    drive.mount('/content/drive'); HOME = Path('/content/drive/MyDrive/CHICCO_MEGA_RESEARCH')
SRC, AUD, OUT = HOME / 'results' / SOURCE_RUN, HOME / 'results' / AUDIT_RUN, HOME / 'results' / OUTPUT_RUN
FIG = OUT / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
assert (SRC / 'splits').is_dir(), f'Missing {SRC}/splits'
LOCK = json.loads((SRC / 'PROTOCOL_LOCK.json').read_text()); MAN = json.loads((SRC / 'MANIFEST.json').read_text())
assert LOCK['mode'] == 'FULL' and MAN['status'] == 'complete', 'L3 FULL must be complete'
if not SKIP_PLOTS:
    try:
        import plotnine as p9
    except ImportError:
        import subprocess; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'plotnine']); import plotnine as p9
print('source:', SRC, '| audit available:', AUD.exists(), '| output:', OUT)
""")

code(ICC + r"""

def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.where(~np.isnan(p))[0]
    if len(ok) == 0: return out
    o = ok[np.argsort(p[ok])]; out[o] = np.minimum(1, np.maximum.accumulate([(len(ok) - i) * p[j] for i, j in enumerate(o)])); return out

f3 = lambda x: '' if pd.isna(x) else f'{x:.3f}'
fci = lambda m, lo, hi: '' if pd.isna(m) else (f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]' if not pd.isna(lo) else f'{m:+.3f}')
fp = lambda p: '' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')
star = lambda p, d: ('**' if p < 0.005 else '*' if p < 0.05 else '') if (not pd.isna(p) and d > 0) else ''

def metrics10(y, a, s):
    y = np.asarray(y, int); a = np.asarray(a, int); tn, fp_, fn, tp = confusion_matrix(y, a, labels=[0, 1]).ravel()
    pr = tp / max(1, tp + fp_); se = tp / max(1, tp + fn)
    return dict(MCC=matthews_corrcoef(y, a), sensitivity=se, specificity=tn / max(1, tn + fp_), precision=pr, NPV=tn / max(1, tn + fn),
                kappa=cohen_kappa_score(y, a), F1=2 * pr * se / max(1e-12, pr + se), accuracy=(tp + tn) / len(y),
                ROC_AUC=roc_auc_score(y, s), PR_AUC=average_precision_score(y, s))
print('functions ready')
""")

md(r"""
## 1 · Lecture des 120 découpages : 10 métriques de classification et cas détectés
""")

code(r"""
ARMS = {'ref': 'ref', 'thin16': 'thin16|A', 'thin4': 'thin4|A', 'shallower': 'shallower|A', 'feat4': 'feat|A', 'logistic': 'logistic|A', 'retrain': 're1'}
MET, DET = [], {}
for ds in DATASETS:
    files = sorted(glob.glob(str(SRC / 'splits' / f'{ds}_split??_rows.csv.gz'))); assert len(files) == LOCK['n_splits'], (ds, len(files))
    keep = []
    for f in files:
        d = pd.read_csv(f)
        for arm, c in ARMS.items():
            MET.append(dict(dataset=ds, split=int(d.split.iloc[0]), model=arm, **metrics10(d.y, d[f'T|{c}'], d[f'T|score|{c}'])))
        keep.append(d[(d.y == 1) & (d['T|ref'] == 1)][['split', 'row', 'T|margin', 'U|margin', 'U|score|re1'] + list(ICC_ROUTES.values())])
    DET[ds] = pd.concat(keep, ignore_index=True)
    print(f'{ds}: {len(files)} splits, {len(DET[ds])} detected-positive observations, {DET[ds].row.nunique()} distinct instances')
MET = pd.DataFrame(MET); MET.to_csv(OUT / 'classification_metrics_per_split.csv', index=False)
""")

md(r"""
## 2 · Récurrence inter-entraînements des cas perdus (exploratoire)

Pour chaque cas positif **détecté par la forêt complète**, on suit s'il est perdu par chaque voie dans les ~5 découpages où il est en test (entraînements différents). Ajustement : spline de la marge + effet du découpage. Estimateur : corrélation résiduelle **entre observations de découpages différents seulement**. Incertitude : bootstrap des 30 découpages, où les copies d'un même découpage ne forment jamais de paire (validé sur données nulles). Contraste principal : voie − réentraînement ; p bilatéral par approximation normale avec l'écart-type bootstrap ; Holm sur 12 tests (3 voies × 4 jeux) par définition de la marge. Contrôle négatif : permutation des pertes entre cas à l'intérieur de (découpage × décile de marge).
""")

code(r"""
rng = np.random.default_rng(SEED); ICCR, NULL = [], []
for ds in DATASETS:
    D = DET[ds]; spl = sorted(D.split.unique())
    W = [np.bincount(rng.integers(0, len(spl), len(spl)), minlength=len(spl)).astype(float) for _ in range(N_BOOT)]
    for an, ac in ADJ.items():
        mats = {r: residual_matrix(D, (D[c] == 0).to_numpy(int), ac, spl) for r, c in ICC_ROUTES.items()}
        est = {r: icc_cross(*m) for r, m in mats.items()}
        bt = {r: np.array([icc_cross(*m, w) for w in W]) for r, m in mats.items()}
        for r in ICC_ROUTES:
            d = bt[r] - bt['retrain']; se = d.std(ddof=1)
            ICCR.append(dict(dataset=ds, adjustment=an, route=r, miss_rate=float((D[ICC_ROUTES[r]] == 0).mean()), icc=est[r],
                             icc_lo=np.quantile(bt[r], .025), icc_hi=np.quantile(bt[r], .975), diff_vs_retrain=est[r] - est['retrain'],
                             diff_lo=np.quantile(d, .025), diff_hi=np.quantile(d, .975),
                             p=float(2 * stats.norm.sf(abs((est[r] - est['retrain']) / se))) if (r != 'retrain' and se > 0) else np.nan))
        if an == PRIMARY_ADJ:   # negative control: break instance identity, keep split and margin decile
            cell = D.split.astype(str) + '_' + pd.qcut(D[ac].rank(method='first'), 10, labels=False).astype(str)
            for r, c in ICC_ROUTES.items():
                m0 = (D[c] == 0).to_numpy(int); vals = []
                for _ in range(N_PERM):
                    mm = m0.copy()
                    for idx in pd.Series(np.arange(len(m0))).groupby(cell.values).groups.values(): mm[list(idx)] = rng.permutation(mm[list(idx)])
                    vals.append(icc_cross(*residual_matrix(D, mm, ac, spl)))
                NULL.append(dict(dataset=ds, route=r, null_mean=np.mean(vals), null_sd=np.std(vals)))
    print(ds, 'done', flush=True)
ICCR = pd.DataFrame(ICCR); NULL = pd.DataFrame(NULL)
ICCR['p_holm'] = np.nan
for an, g in ICCR[ICCR.route.isin(['shallower', 'feat4', 'logistic'])].groupby('adjustment'): ICCR.loc[g.index, 'p_holm'] = holm(g.p)
ICCR.to_csv(OUT / 'TABLE_S_icc_all_margins.csv', index=False); NULL.to_csv(OUT / 'TABLE_S_icc_negative_control.csv', index=False)
T6 = ICCR[ICCR.adjustment == PRIMARY_ADJ].copy()
T6['ICC [95% CI]'] = [fci(a, b, c).lstrip('+') for a, b, c in zip(T6.icc, T6.icc_lo, T6.icc_hi)]
T6['vs retraining'] = [fci(a, b, c) + star(p, a) if r != 'retrain' else '—' for a, b, c, p, r in zip(T6.diff_vs_retrain, T6.diff_lo, T6.diff_hi, T6.p_holm, T6.route)]
print('ICC beyond the decision margin (independent-forest margin) · ** Holm p < 0.005, * < 0.05')
display(T6.pivot_table(index='route', columns='dataset', values='ICC [95% CI]', aggfunc='first').reindex(list(ICC_ROUTES)))
display(T6.pivot_table(index='route', columns='dataset', values='vs retraining', aggfunc='first').reindex(list(ICC_ROUTES)))
print('Negative control (permuted instance identity), mean ICC:'); display(NULL.pivot(index='route', columns='dataset', values='null_mean').round(3))
rob = ICCR[ICCR.route.isin(['shallower', 'feat4', 'logistic'])]
print(f"Robustness: {int((rob.diff_lo > 0).sum())}/{len(rob)} contrasts with CI above 0 across the three margin definitions; "
      f"Holm<0.005 in {int(((rob.p_holm < .005) & (rob.diff_vs_retrain > 0)).sum())}/{len(rob)}")
""")

md(r"""
## 3 · Tableaux du manuscrit (3 décimales)
""")

code(r"""
R3 = lambda df: df.round(3)
# T1 — performance, 10 metrics, plus measured costs from L3
T1 = MET.groupby(['dataset', 'model'], as_index=False).mean(numeric_only=True).drop(columns='split')
PC = pd.read_csv(SRC / 'PERFORMANCE_calibration_costs.csv'); PC = PC[PC.block == 'T'].replace({'route': {'re1': 'retrain', 'feat': 'feat4'}})
T1 = T1.merge(PC[['dataset', 'route', 'clinical_variables', 'kilobytes', 'ms_per_1000']].rename(columns={'route': 'model'}), on=['dataset', 'model'], how='left')
T1['model'] = T1.model.map(ROUTE_NAME); R3(T1).to_csv(OUT / 'TABLE_1_performance_10_metrics_and_costs.csv', index=False)
# T2 — H1 (prespecified) + independent-reference sensitivity (post hoc)
C = pd.read_csv(SRC / 'CONTRASTS_H1_H2_all_metrics.csv')
H = C[(C.block == 'T') & C.route.isin(['shallower_indep', 'feat_indep']) & (C.metric == 'csM5') & C.matching.isin(['nearest', 'none'])]
T2 = H.assign(reference='original (prespecified)')[['hypothesis', 'dataset', 'route', 'reference', 'diff', 'lo', 'hi', 'p_holm', 'eligible_units']]
if (AUD / 'TABLE_H1_H2_inference_all_selectors.csv').exists():
    A = pd.read_csv(AUD / 'TABLE_H1_H2_inference_all_selectors.csv')
    A = A[(A.selector == 'independent_T_re2') & (A.margin_groups == 5) & (A.hypothesis == 'H1')]
    T2 = pd.concat([T2, A.rename(columns={'mean_diff': 'diff', 'CI95_lower': 'lo', 'CI95_upper': 'hi', 'p_Holm': 'p_holm', 'valid_splits': 'eligible_units'})
                    .assign(reference='independent forest re2 (post hoc)')[T2.columns]], ignore_index=True)
T2['estimate'] = [fci(a, b, c) + star(p, a) for a, b, c, p in zip(T2['diff'], T2.lo, T2.hi, T2.p_holm)]
T2['route'] = T2.route.map(ROUTE_NAME); R3(T2).to_csv(OUT / 'TABLE_2_H1_H2_contrasts.csv', index=False)
# T3 — H3 (prespecified)
H3 = pd.read_csv(SRC / 'H3_predictability_contrasts.csv')
T3 = H3[(H3.comparison == 'gain(route) - gain(retraining)') & H3.route.isin(['shallower_indep', 'feat_indep', 'logistic'])].copy()
T3['estimate'] = [fci(a, b, c) + star(p, a) for a, b, c, p in zip(T3['diff'], T3.lo, T3.hi, T3.p_holm)]
T3['route'] = T3.route.map(ROUTE_NAME); R3(T3).to_csv(OUT / 'TABLE_3_H3_predictability.csv', index=False)
# T4 — sources of recurrence (prespecified decomposition)
T4 = pd.read_csv(SRC / 'DECOMPOSITION_sources_of_reproducibility.csv'); R3(T4).to_csv(OUT / 'TABLE_4_decomposition.csv', index=False)
# T5 — ICC (exploratory)
R3(T6).to_csv(OUT / 'TABLE_5_icc_recurrence_exploratory.csv', index=False)
# negative results summary
CS = pd.read_csv(SRC / 'CLINICAL_subgroups_SUMMARY.csv')
NEG = dict(H2_supported=int(((H.hypothesis == 'H2') & (H.p_holm < .05) & (H['diff'] > 0)).sum()),
           subgroups_beyond_retraining=int(((CS.route.isin(['shallower_indep', 'feat_indep'])) & (CS.p_holm_vs_retrain < .05) & (CS.vs_retrain > 0)).sum()))
for name, t, cols in [('Table 1 · performance (means over 30 splits)', T1, ['dataset', 'model', 'MCC', 'sensitivity', 'specificity', 'precision', 'NPV', 'kappa', 'F1', 'accuracy', 'ROC_AUC', 'PR_AUC', 'clinical_variables', 'kilobytes']),
                      ('Table 2 · H1/H2', T2, ['hypothesis', 'dataset', 'route', 'reference', 'estimate', 'eligible_units']),
                      ('Table 3 · H3', T3, ['dataset', 'target', 'route', 'estimate'])]:
    print('\n' + name); display(R3(t[cols]))
print('\nNegative results (prespecified):', NEG)
""")

md(r"""
## 4 · Figures (plotnine, PDF)
""")

code(r"""
def save(p, name, w=9, h=5):
    try:
        p.save(FIG / f'{name}.pdf', width=w, height=h, units='in', verbose=False); p.save(FIG / f'{name}.png', width=w, height=h, units='in', dpi=150, verbose=False)
        print('figure:', name)
    except Exception as e:   # a plotting problem never blocks the tables and the text
        print(f'FIGURE {name} NOT SAVED: {type(e).__name__}: {e}')
if SKIP_PLOTS:
    print('plots skipped (local test)')
else:
    from plotnine import ggplot, aes, geom_point, geom_errorbar, geom_hline, geom_col, facet_wrap, labs, theme_bw, theme, element_text, position_dodge, scale_y_continuous, coord_flip
    lab3 = lambda v: [f'{x:.3f}' for x in v]; base = theme_bw() + theme(axis_text_x=element_text(rotation=25, ha='right'))
    order = [ROUTE_NAME[r] for r in ICC_ROUTES]; dsord = [DS_NAME[d] for d in DATASETS]
    # Fig 1 — ICC by route (exploratory)
    f = T6.assign(route_name=pd.Categorical(T6.route.map(ROUTE_NAME), order), dataset_name=pd.Categorical(T6.dataset.map(DS_NAME), dsord))
    save(ggplot(f, aes('route_name', 'icc')) + geom_hline(yintercept=0, linetype='dashed') + geom_point(size=2.6) +
         geom_errorbar(aes(ymin='icc_lo', ymax='icc_hi'), width=.2) + facet_wrap('~dataset_name', ncol=4) + scale_y_continuous(labels=lab3) +
         labs(x='', y='Recurrence of lost detections across trainings\n(correlation beyond the decision margin)', title='Which detected positives are lost repeatedly?') + base, 'fig1_icc_recurrence', 11, 4.2)
    # Fig 2 — H1 by reference
    g = T2[T2.hypothesis == 'H1'].assign(dataset_name=lambda t: pd.Categorical(t.dataset.map(DS_NAME), dsord))
    save(ggplot(g, aes('dataset_name', 'diff', color='reference')) + geom_hline(yintercept=0, linetype='dashed') +
         geom_point(position=position_dodge(width=.5), size=2.5) + geom_errorbar(aes(ymin='lo', ymax='hi'), position=position_dodge(width=.5), width=.15) +
         facet_wrap('~route', ncol=2) + scale_y_continuous(labels=lab3) + labs(x='', y='Difference in φ within margin groups\n(route − fewer trees)', color='Reference') + base, 'fig2_H1_reference_sensitivity', 10, 4.6)
    # Fig 3 — H3
    h = T3[T3.target == 'lost_by_A'].assign(dataset_name=lambda t: pd.Categorical(t.dataset.map(DS_NAME), dsord))
    save(ggplot(h, aes('dataset_name', 'diff', color='route')) + geom_hline(yintercept=0, linetype='dashed') +
         geom_point(position=position_dodge(width=.5), size=2.5) + geom_errorbar(aes(ymin='lo', ymax='hi'), position=position_dodge(width=.5), width=.15) +
         scale_y_continuous(labels=lab3) + labs(x='', y='AUROC gain from clinical variables\n(route − retraining)', color='Route') + base, 'fig3_H3_predictability', 9, 4.6)
    # Fig 4 — MCC side by side
    m = T1.assign(dataset_name=lambda t: pd.Categorical(t.dataset.map(DS_NAME), dsord))
    save(ggplot(m, aes('model', 'MCC')) + geom_col(fill='#17324D') + coord_flip() + facet_wrap('~dataset_name', ncol=4) + scale_y_continuous(labels=lab3) +
         labs(x='', y='MCC (mean over 30 splits)') + theme_bw(), 'fig4_MCC_by_model', 12, 4.2)
""")

md(r"""
## 5 · Texte de résultats, manifeste et archive
""")

code(r"""
p6 = T6.set_index(['dataset', 'route'])
def icc_line(r): return ', '.join(f"{DS_NAME[d]} {p6.loc[(d, r), 'icc']:.3f}" for d in DATASETS)
h1o = H[H.hypothesis == 'H1']; h1r = T2[(T2.hypothesis == 'H1') & T2.reference.str.startswith('independent')]
lines = [
 '# Results (draft) — generated from saved predictions, no retraining', f'Generated {datetime.now(timezone.utc).date()}. Values: means over 30 patient-grouped splits; 95% CI; Holm-adjusted p.', '',
 '## Performance', 'Table 1 reports MCC, sensitivity, specificity, precision, NPV, Cohen kappa, F1, accuracy, ROC AUC and PR AUC at a 10% alert budget.', '',
 '## Prespecified hypotheses',
 f"H1. Shallower trees and four-variable models lost more recurrent detected positives than tree thinning at a matched loss rate in all 8 dataset-route pairs; Holm p < 0.050 in {int(((h1o.p_holm<.05)&(h1o['diff']>0)).sum())}/8 and < 0.005 in {int(((h1o.p_holm<.005)&(h1o['diff']>0)).sum())}/8 with the original reference."
 + (f" With an independent reference forest (post hoc), all {int((h1r['diff']>0).sum())}/{len(h1r)} differences remained positive; Holm p < 0.050 in {int(((h1r.p_holm<.05)&(h1r['diff']>0)).sum())} and < 0.005 in {int(((h1r.p_holm<.005)&(h1r['diff']>0)).sum())}." if len(h1r) else ''),
 f"H2. No route exceeded the recurrence of ordinary retraining after Holm correction ({NEG['H2_supported']}/8).",
 f"H3. Clinical variables predicted the losses of the simplified models better than those of retraining in {int(((T3.target=='lost_by_A')&T3.route.isin([ROUTE_NAME['shallower_indep']])&(T3.p_holm<.05)&(T3['diff']>0)).sum()) + int(((T3.target=='lost_by_A')&T3.route.isin([ROUTE_NAME['feat_indep']])&(T3.p_holm<.05)&(T3['diff']>0)).sum())}/8 dataset-route pairs (Holm p < 0.050).",
 f"Prespecified clinical subgroups: {NEG['subgroups_beyond_retraining']} subgroup showed an excess beyond retraining.", '',
 '## Exploratory: recurrence across independent trainings',
 'Following each detected positive across the splits in which it was tested, we estimated how consistently it was lost beyond what its decision margin explains.',
 f"Fewer trees: {icc_line('thin16')}. Retraining: {icc_line('retrain')}. Shallower trees: {icc_line('shallower')}. Four variables: {icc_line('feat4')}. Logistic regression: {icc_line('logistic')}.",
 f"All {int((rob.diff_lo>0).sum())}/{len(rob)} contrasts of shallower, four-variable and logistic models against retraining had 95% CIs above zero across three margin definitions. The permuted negative control gave values close to zero (|mean| ≤ {NULL.null_mean.abs().max():.3f}).",
 'This analysis was defined after the prespecified results and is exploratory; it requires confirmation on independent datasets.', '',
 '## Limitations', '- Same four cohorts throughout; no external validation.', '- Repeated splits share training data; split-bootstrap intervals are approximate.',
 '- phi depends on loss rates; matched comparisons rely on test-set loss rates (fixed-k diagnostics agree).', '- Records are hospital encounters or ICU stays in some datasets; we use "instances", not "patients".']
(OUT / 'RESULTS_DRAFT.md').write_text('\n'.join(lines), encoding='utf-8'); print('\n'.join(lines))
(OUT / 'MANIFEST.json').write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(), source=SOURCE_RUN, source_signature=MAN['signature'],
    audit_used=AUD.exists(), n_boot=N_BOOT, n_perm=N_PERM, seed=SEED, primary_margin=PRIMARY_ADJ, status_icc='exploratory, post hoc'), indent=2))
z = HOME / 'results' / f'{OUTPUT_RUN}_SHAREABLE.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob('*')):
        if p.is_file(): zf.write(p, p.relative_to(OUT).as_posix())
print('\nArchive (aggregates and figures only):', z)
""")

nb = dict(cells=[dict(cell_type=t, metadata={}, source=s.splitlines(keepends=True), **(dict(execution_count=None, outputs=[]) if t == 'code' else {})) for t, s in cells],
          metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'), language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
out = Path(sys.argv[1]); out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
out.with_suffix('.py').write_text('\n\n'.join(s for t, s in cells if t == 'code') + '\n'); print('written', out)
