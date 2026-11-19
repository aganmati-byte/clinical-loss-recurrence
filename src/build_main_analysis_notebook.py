"""Builds 11_lightweight_routes_L3.ipynb: publication-grade study of simplification routes and recurrently missed cases.
Loaders and core functions are copied verbatim from notebook 09 (same as L2)."""
import json, sys
from pathlib import Path

SRC09 = Path(sys.argv[1]).read_text(); OUTFILE = Path(sys.argv[2])
def between(start, end):
    i = SRC09.index(start); j = SRC09.index(end, i); return SRC09[i:j].rstrip() + '\n'
LOADERS = between('def download(url, path):', 'DATA, SKIPPED = {}, {}')
CORE = between('def grouped_split(', 'def run_split(')
FEATFRAME = between('def feature_frame(', 'PRED = []')

cells = []
def md(s): cells.append(('markdown', s.strip('\n')))
def code(s): cells.append(('code', s.strip('\n')))

# =====================================================================================================================
md(r"""
# Lightweight Classifiers — **L3 : étude autonome des voies de simplification et des cas manqués de façon récurrente**

**Question.** La voie utilisée pour simplifier un classifieur clinique (moins d'arbres, moins de profondeur, moins de variables cliniques, modèle logistique compact) change-t-elle *quels* patients positifs sont perdus — de façon reproductible, prévisible et cliniquement lisible — au-delà de la marge de décision de départ, du taux de perte, de la variabilité d'un simple ré-entraînement et de la re-sélection des variables ?

**Statut des preuves.** L1 et L2 sont **exploratoires** (ce sont eux qui ont fait naître les hypothèses). L3 :
- **Étape A (analyse seule, aucun ré-entraînement)** : audit de L2 à partir des décisions patient par patient déjà sur le Drive — appariement par k le plus proche, 5/10/20 groupes de marge, marge continue, Holm corrigé, contrôle des seuils. Résultat étiqueté *exploratoire*.
- **Étape B (nouvel entraînement)** : **nouveaux découpages** (graines 20000 + 37·s, disjointes de L1/L2), hypothèses et critères de décision fixés dans `PROTOCOL_LOCK.json` *avant* toute exécution. Mêmes cohortes : c'est une ré-estimation pré-enregistrée, **pas** une réplication sur une population indépendante (limite écrite dans le manifeste).

**Hypothèses principales (référence réglée, 4 datasets, Holm par famille de 8 tests)**
| | Contraste par découpage | Ce qu'il établit |
|---|---|---|
| **H1** | φ\|marge(voie) − φ\|marge(réduction d'arbres au **k observé le plus proche** en taux de perte, tolérance fixée), **sur les mêmes groupes de marge** | la voie perd des patients plus reproductibles que la réduction d'arbres à perte égale |
| **H2** | φ\|marge(voie) − φ\|marge(ré-entraînement complet), **sur les mêmes groupes de marge** | la reproductibilité dépasse le plancher d'un simple ré-entraînement |
| **H3** | gain de prévisibilité (marge + variables vs marge seule) de la voie − même gain pour le ré-entraînement | les pertes ont une structure clinique que le ré-entraînement n'a pas |

Voies testées : **profondeur réduite** et **4 variables cliniques**, chacune dans sa version la plus exigeante (*tout le processus* refait indépendamment : réglage de profondeur ou sélection des variables). Les versions « configuration fixe, autre graine » décomposent la source de la reproductibilité.

**Critère de décision (fixé à l'avance)** : GO / REVISE / STOP imprimé automatiquement à la fin, avec la liste des affirmations soutenues, réfutées ou non testables. Une différence de φ significative ne suffit **pas** à parler d'importance clinique.

**Modes** : `SMOKE_TEST` (données synthétiques, test technique de bout en bout, ~3 min) · `PILOT` (vraies données, 3 découpages) · `FULL` (30 découpages : l'analyse confirmatoire). Tout est sauvegardé sur le Drive ; la reprise est automatique.
""")

# =====================================================================================================================
code(r"""
import os, sys, io, re, json, time, zipfile, hashlib, pickle, platform, warnings, gc, urllib.request, subprocess, shutil, zlib
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import numpy as np, pandas as pd, scipy, sklearn
from scipy import stats
warnings.filterwarnings('ignore')

# ======================= USER CONFIGURATION =======================
MODE        = 'SMOKE_TEST'      # 'SMOKE_TEST' (synthetic, technical test) | 'PILOT' (real data, 3 splits) | 'FULL' (30 splits, confirmatory)
RUN_TAG     = 'L3_ROUTES_20261118_V3'
DATASETS    = ['diabetes_130', 'support2', 'physionet_2012', 'gusto']
RUN_ARTICLE1_REFERENCE = True   # sensitivity block U (unlimited depth, as in article 1)
RUN_GUSTO_REGIONS      = True   # leave-one-region-out on GUSTO-I (internal geographic validation)
RUN_BOOSTING           = True   # limited secondary experiment with gradient boosting (truncation is NOT equivalent to tree thinning)
BOOST_DATASETS         = ['diabetes_130', 'gusto']
L2_RUN              = 'LIGHTWEIGHT_ROUTES_L2_20261117'                  # read only (stage A)
L2_PHYSIONET_V2_RUN = 'LIGHTWEIGHT_ROUTES_L2_20261117_PHYSIONET_V2'     # read only; replaces the v1 PhysioNet rows in stage A when present
# Optional external validation: disabled. See section 9 for the input schema. Never upload restricted data to a shared service.
EXTERNAL = dict(enabled=False, csv='', name='external',
                attestation=dict(same_clinical_target=False, same_prediction_horizon=False, same_time_origin=False,
                                 same_feature_availability_window=False, harmonised_variable_definitions=False,
                                 independent_population=False, data_use_agreement_allows_this_analysis=False))
# ==================================================================
assert MODE in ('SMOKE_TEST', 'PILOT', 'FULL'), MODE
N_SPLITS     = {'SMOKE_TEST': 3, 'PILOT': 3, 'FULL': 30}[MODE]
MAX_REGIONS  = {'SMOKE_TEST': None, 'PILOT': 3, 'FULL': None}[MODE]
BOOST_SPLITS = {'SMOKE_TEST': 2, 'PILOT': 2, 'FULL': 10}[MODE]
if MODE == 'SMOKE_TEST': DATASETS, BOOST_DATASETS = ['synthetic'], ['synthetic']
RUN_NAME = f'{RUN_TAG}_{MODE}'

# ---- protocol constants (part of the lock)
BUDGET, M_REF, N_FEAT = 0.10, 128, 4
THIN_KS = [48, 40, 32, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2]   # disjoint A = trees [0,k), B = [k,2k); k = 64 excluded (complementary halves)
DEPTH_GRID, TUNE_TREES = [None, 16, 12, 8, 6, 4], 32
LOGISTIC_C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
SPLIT_SEED_BASE, REGION_SEED_BASE = 20000, 40000                # L1/L2 used 1000 + 37 s and 5000 + 37 r
MARGIN_GROUPS, PRIMARY_GROUPS, MIN_PER_GROUP = [5, 10, 20], 5, 15
MATCH_TOL_ABS, MATCH_TOL_REL, MIN_ELIGIBLE = 0.02, 0.20, 2 / 3
ALERT_WINDOW = (0.09, 0.11)                                    # a model is a fair 10%-budget comparator only if its VALIDATION alert rate is in [9%, 11%]
BOOST_ITERS, BOOST_TRUNC = 200, [100, 50, 25, 12, 6, 3]
BLOCKS = ['T', 'U'] if RUN_ARTICLE1_REFERENCE else ['T']
BLOCK_NAME = {'T': 'tuned reference (primary)', 'U': 'article-1 reference (sensitivity)', 'R': 'tuned reference, held-out region'}
PRIMARY_ROUTES = ['shallower_indep', 'feat_indep']

try:
    from google.colab import drive
    drive.mount('/content/drive'); PROJECT_HOME = Path('/content/drive/MyDrive/CHICCO_MEGA_RESEARCH'); ENV = 'google_colab_drive'
except ImportError:
    local = os.environ.get('CHICCO_LOCAL_DRIVE_ROOT')
    if not local: raise RuntimeError('Open in Google Colab, or set CHICCO_LOCAL_DRIVE_ROOT for a local mirror.')
    PROJECT_HOME = Path(local).expanduser().resolve(); ENV = 'explicit_local_drive_mirror'
RAW, PREP = PROJECT_HOME / 'data' / 'raw', PROJECT_HOME / 'data' / 'prepared'
OUT = PROJECT_HOME / 'results' / RUN_NAME
for d in [RAW, PREP, OUT, OUT / 'splits', OUT / 'regions', OUT / 'boost', OUT / 'figures', OUT / 'audit_L2']: d.mkdir(parents=True, exist_ok=True)
try:
    from IPython.display import display
except ImportError:
    display = lambda x: print(x.to_string() if hasattr(x, 'to_string') else x)
P2012_SETS = ['a', 'b']
_l = PROJECT_HOME / 'results' / 'EXCESS_REPLICATION_20261110_R1' / 'PROTOCOL_LOCK.json'
if _l.exists(): P2012_SETS = json.loads(_l.read_text()).get('p2012_sets', P2012_SETS)

CONFIG = dict(
    run_name=RUN_NAME, mode=MODE, datasets=DATASETS, n_splits=N_SPLITS, budget=BUDGET, m_ref=M_REF, thin_ks=THIN_KS, n_feat=N_FEAT,
    depth_grid=DEPTH_GRID, tune_trees=TUNE_TREES, logistic_c_grid=LOGISTIC_C_GRID, blocks=BLOCKS, gusto_regions=RUN_GUSTO_REGIONS,
    max_regions=MAX_REGIONS, boosting=dict(enabled=RUN_BOOSTING, datasets=BOOST_DATASETS, splits=BOOST_SPLITS, iters=BOOST_ITERS, truncation=BOOST_TRUNC),
    p2012_sets=P2012_SETS, split='patient-grouped train 65% / validation 15% / test 20%', seeds=dict(split=f'{SPLIT_SEED_BASE} + 37*s', region=f'{REGION_SEED_BASE} + 37*r'),
    conditioning=dict(margin_groups=MARGIN_GROUPS, primary=PRIMARY_GROUPS, min_per_group=MIN_PER_GROUP, ties='tied margins always share a group',
                      continuous='logistic lost_B ~ lost_A + cubic spline(margin), coefficient of lost_A (log odds ratio)',
                      common_support='primary contrasts compare two phi on the same margin groups (those where both are defined), with the same weights; coverage reported'),
    matching=dict(primary='nearest observed thinning k by loss rate', tolerance=f'|delta| <= max({MATCH_TOL_ABS}, {MATCH_TOL_REL} x route loss rate)',
                  min_eligible_fraction=round(MIN_ELIGIBLE, 3), alert_budget_rule=dict(window=list(ALERT_WINDOW), measured_on='validation set only; thresholds and decisions unchanged; no tie-breaking', thinning='both A and B eligible; nearest loss rate chosen among eligible configurations only; no fallback', routes='reference, route A and route B eligible, else the unit is infeasible for H1 and H2', retraining='both retrained forests eligible for H2', test_alert_rates='outcomes only'), sensitivity='linear interpolation between observed k (no extrapolation)'),
    hypotheses=dict(
        H1='phi|margin(route) - phi|margin(thinning at the nearest observed loss rate) > 0, both on their common margin-group support; routes shallower_indep and feat_indep; block T; Holm over 2 routes x datasets',
        H2='phi|margin(route) - phi|margin(full-model retraining) > 0, both on their common margin-group support; same routes; Holm over 2 routes x datasets',
        H3='AUROC gain (GB margin+variables vs GB margin only, cross-fitted) for losses of the route minus the same gain for retraining losses > 0; Holm over 2 routes x datasets',
        inference='paired per-split differences, Nadeau-Bengio corrected t (95% CI); success = Holm-adjusted p < 0.05 and a positive difference'),
    clinical=dict(subgroups='prespecified from data dictionaries (section 1), never chosen on test data',
                  metric='observed / expected recurrent losses, expected from the loss rate within reference-margin deciles of the same split; route compared with retraining; Holm within dataset x route'),
    decision_rule=dict(
        GO='for at least one primary route: H1 supported in >= 3 datasets AND (H2 or H3 supported in >= 2 datasets) AND >= 75% of robustness checks with the same sign AND a margin-adjusted subgroup excess beyond retraining in >= 2 datasets',
        STOP='H1 supported in <= 1 dataset for both routes, OR neither H2 nor H3 supported in any dataset for both routes',
        REVISE='anything else'),
    regions_inference='unit = held-out region; exact sign test and Wilcoxon signed-rank; descriptive per-region table; overlap of training populations acknowledged',
    external_inference='patient-level (group_id) cluster bootstrap',
    protocol_version='2026-11-18_L3_v3_validation_alert_window')
lock = OUT / 'PROTOCOL_LOCK.json'
if lock.exists() and json.loads(lock.read_text()) != CONFIG:
    raise RuntimeError(f'{OUT} already holds a run with another protocol. Change RUN_TAG; earlier runs are never overwritten.')
lock.write_text(json.dumps(CONFIG, indent=2))
SIGNATURE = hashlib.sha256(json.dumps(CONFIG, sort_keys=True).encode()).hexdigest()[:16]
assert SPLIT_SEED_BASE > 1000 + 37 * 99 + 8000 + 1 and REGION_SEED_BASE > SPLIT_SEED_BASE + 37 * 99 + 9000, 'L3 seeds overlap earlier runs'
print('ENV:', ENV, '| MODE:', MODE, '| results ->', OUT, '| sklearn', sklearn.__version__)
print(f'{N_SPLITS} splits per dataset | blocks {BLOCKS} | regions {RUN_GUSTO_REGIONS} | boosting {RUN_BOOSTING} | signature {SIGNATURE}')
if MODE != 'FULL': print('NOTE: only MODE = FULL produces results. SMOKE_TEST and PILOT check that the code runs.')
""")

# =====================================================================================================================
md(r"""
## 1 · Données et sous-groupes cliniques pré-spécifiés

Chargeurs identiques aux notebooks 09/L2 (mêmes fichiers, mêmes empreintes). Les sous-groupes sont fixés **ici, avant tout résultat**, à partir des dictionnaires de données et de seuils cliniques usuels — jamais choisis sur les données de test :

| Dataset | Sous-groupes |
|---|---|
| Diabetes 130 | âge (<60, 60–79, ≥80) · hospitalisations l'année précédente (0, 1, ≥2) · sexe |
| SUPPORT2 | âge (<65, 65–79, ≥80) · classe de maladie (`dzclass`) · comorbidités (0–1, 2–3, ≥4) · sexe |
| PhysioNet 2012 | âge (<65, 65–79, ≥80) · type de réanimation · Glasgow (dernier, 3–8, 9–13, 14–15) · sexe |
| GUSTO-I | âge (<65, 65–74, ≥75) · Killip (I vs II–IV) · pression systolique (<100 vs ≥100 mmHg) · sexe |

En mode `SMOKE_TEST`, un jeu **synthétique** (âge, sexe, 4 régions, visites répétées) remplace les vraies données : il teste le code, il ne produit aucun résultat.
""")

code(LOADERS + r"""
def load_synthetic():
    # TECHNICAL TEST ONLY. Patient-grouped, two informative interactions, four regions.
    rng = np.random.default_rng(7); n_pat = 8000; vis = rng.choice([1, 1, 1, 2], n_pat); pid = np.repeat(np.arange(n_pat), vis); n = len(pid)
    age = np.clip(rng.normal(64, 13, n_pat), 20, 98)[pid]; sex = rng.choice(['female', 'male'], n_pat)[pid]
    X = pd.DataFrame({'age': age.round(1), 'sex': sex, 'site': rng.choice(['a', 'b', 'c'], n)})
    for j in range(8): X[f'x{j}'] = rng.normal(0, 1, n)
    X.loc[rng.random(n) < 0.05, 'x3'] = np.nan
    z = -2.3 + 0.035 * (age - 64) + 0.9 * X.x0 + 0.6 * X.x1 * (age > 70) + 0.5 * X.x2 - 0.4 * (sex == 'female') + 0.3 * np.nan_to_num(X.x3) ** 2 + rng.normal(0, .3, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z.to_numpy()))).astype(int)
    SYNTH_REGIONS[:] = list(rng.integers(1, 5, n_pat)[pid])
    return X, y, np.array([f'p{p}' for p in pid]), dict(dataset='SYNTHETIC (technical test only)', task='synthetic binary outcome', group='synthetic patient id')
SYNTH_REGIONS = []
LOADERS['synthetic'] = load_synthetic

# ---- prespecified clinical subgroups (labels only depend on predictors, never on outcomes or results)
def _col(X, name):
    norm = lambda c: str(c).lower().replace('.', '').replace('_', '').replace(' ', '')
    hits = [c for c in X.columns if norm(c) == norm(name)]
    if not hits: raise KeyError(f'prespecified subgroup variable {name!r} not found; columns: {list(X.columns)[:40]}')
    return X[hits[0]]

def _band(v, cuts, labels):
    v = pd.to_numeric(v, errors='coerce').to_numpy(float); out = np.full(len(v), 'missing', dtype=object); ok = ~np.isnan(v)
    out[ok] = np.array(labels, dtype=object)[np.digitize(v[ok], cuts)]; return out

def _sex(v):
    s = v.astype(str).str.strip().str.lower().replace({'0': 'female', '1': 'male', '0.0': 'female', '1.0': 'male', 'f': 'female', 'm': 'male'})
    return np.where(s.isin(['female', 'male']), s, 'missing').astype(object)

def subgroups_of(name, X):
    if name == 'diabetes_130':
        low = pd.to_numeric(_col(X, 'age').astype(str).str.extract(r'\[(\d+)')[0], errors='coerce')
        return {'age': _band(low, [60, 80], ['<60', '60-79', '>=80']),
                'prior inpatient admissions': _band(_col(X, 'number_inpatient'), [1, 2], ['0', '1', '>=2']), 'sex': _sex(_col(X, 'gender'))}
    if name == 'support2':
        return {'age': _band(_col(X, 'age'), [65, 80], ['<65', '65-79', '>=80']), 'disease class': _col(X, 'dzclass').astype(str).to_numpy(object),
                'comorbidities': _band(_col(X, 'num.co'), [2, 4], ['0-1', '2-3', '>=4']), 'sex': _sex(_col(X, 'sex'))}
    if name == 'physionet_2012':
        icu = _col(X, 'ICUType__last').astype(str).str.replace(r'\.0$', '', regex=True)
        return {'age': _band(_col(X, 'Age__last'), [65, 80], ['<65', '65-79', '>=80']),
                'ICU type': icu.map({'1': 'coronary care', '2': 'cardiac surgery recovery', '3': 'medical', '4': 'surgical'}).fillna('missing').to_numpy(object),
                'Glasgow coma scale (last)': _band(_col(X, 'GCS__last'), [9, 14], ['3-8', '9-13', '14-15']), 'sex': _sex(_col(X, 'Gender__last'))}
    if name == 'gusto':
        k = _col(X, 'Killip').astype(str).str.strip()
        return {'age': _band(_col(X, 'age'), [65, 75], ['<65', '65-74', '>=75']), 'Killip class': np.where(k == 'I', 'I', np.where(k.isin(['II', 'III', 'IV']), 'II-IV', 'missing')).astype(object),
                'systolic blood pressure': _band(_col(X, 'sysbp'), [100], ['<100 mmHg', '>=100 mmHg']), 'sex': _sex(_col(X, 'sex'))}
    if name == 'synthetic':
        return {'age': _band(_col(X, 'age'), [65, 75], ['<65', '65-74', '>=75']), 'sex': _sex(_col(X, 'sex'))}
    raise KeyError(f'no prespecified subgroups for {name}')

DATA, SKIPPED, SUBGROUPS = {}, {}, {}
for name in DATASETS:
    try:
        X, y, g, meta = LOADERS[name](); y, g = np.asarray(y).astype(int), np.asarray(g); assert set(np.unique(y)) == {0, 1} and len(X) == len(y) == len(g), 'incoherent data'
        DATA[name] = (X, y, g, meta); SUBGROUPS[name] = subgroups_of(name, X)
        print(f'{name:16s} {len(y):7d} rows  {int(y.sum()):6d} events ({100 * y.mean():.1f}%)  {X.shape[1]} variables  {len(set(g))} patients/stays')
        for v, lab in SUBGROUPS[name].items(): print(f'{"":18s}{v}: ' + ', '.join(f'{k} {c}' for k, c in sorted(Counter(lab).items())))
    except KeyError as e:
        raise                                            # a missing prespecified subgroup variable is a protocol error: fail loudly
    except Exception as e:
        SKIPPED[name] = f'{type(e).__name__}: {e}'; print(f'{name:16s} SKIPPED: {SKIPPED[name]}')
assert DATA, 'No dataset could be loaded.'
""")

# =====================================================================================================================
md(r"""
## 2 · Étape A — audit de L2 sans ré-entraînement (exploratoire)

Lit les décisions patient par patient de L2 sur le Drive (`results/LIGHTWEIGHT_ROUTES_L2_…/splits`). Si le run PhysioNet v2 existe, il **remplace** les lignes PhysioNet v1 (variables regroupées par mesure). Calcule exactement les mêmes métriques que l'étape B (section 5) : appariement au k le plus proche, 5/10/20 groupes de marge, marge continue, Holm aligné sur les lignes. Si L2 n'est pas sur le Drive, l'étape est sautée (pas d'erreur).
""")

code(r"""
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, SplineTransformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

""" + CORE + r"""
# ---------------- statistics shared by stages A and B ----------------
def nb_p(x, nt, ntr):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; J = len(x)
    if J < 2 or x.var(ddof=1) == 0: return np.nan
    return float(2 * stats.t.sf(abs(x.mean() / np.sqrt((1 / J + nt / ntr) * x.var(ddof=1))), J - 1))

def holm(p):
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.where(~np.isnan(p))[0]
    if len(ok) == 0: return out
    order = ok[np.argsort(p[ok])]; adj = np.maximum.accumulate([(len(ok) - i) * p[j] for i, j in enumerate(order)])
    out[order] = np.minimum(1, adj); return out

def holm_by(df, keys, col='p', out='p_holm'):
    # Holm within each family, assigned by the original row index (fixes the L2 misalignment)
    df[out] = np.nan
    for _, g in df.groupby(keys, sort=False, dropna=False): df.loc[g.index, out] = holm(g[col].to_numpy())
    return df

fmt = lambda t, d=2: 'n/a' if pd.isna(t[0]) else (f'{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]' if not pd.isna(t[1]) else f'{t[0]:+.{d}f}')
pv = lambda p: '' if pd.isna(p) else ('<0.001' if p < 0.001 else f'{p:.3f}')

def phi_of(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if (len(a) > 1 and a.min() != a.max() and b.min() != b.max()) else np.nan

def margin_groups(mg, G):
    # quantile groups of the reference margin; tied margins always fall in the same group
    n = len(mg); k = max(1, min(G, n // MIN_PER_GROUP))
    if k == 1: return np.zeros(n, int)
    return pd.qcut(pd.Series(mg), k, labels=False, duplicates='drop').to_numpy()

def phi_groups(A, B, q):
    # per-margin-group phi (nan where undefined) and group sizes; the groups depend only on the reference margin,
    # so within one split they are identical for every pair of simplified models -> common support is well defined
    ids = np.unique(q); return np.array([phi_of(A[q == j], B[q == j]) for j in ids], float), np.array([(q == j).sum() for j in ids], float)

def wavg(phis, w, mask):
    return float(np.average(phis[mask], weights=w[mask])) if mask.any() else np.nan

def logor_continuous(A, B, mg):
    # conditional association: logistic lost_B ~ lost_A + cubic spline of the margin (mild ridge, C = 10)
    if len(A) < 30 or A.min() == A.max() or B.min() == B.max(): return np.nan
    S = SplineTransformer(n_knots=5, degree=3).fit_transform(((mg - mg.mean()) / (mg.std() + 1e-12)).reshape(-1, 1))
    m = LogisticRegression(C=10.0, max_iter=2000).fit(np.column_stack([A.astype(float), S]), B.astype(int)); return float(m.coef_[0, 0])

def pair_stats(d, b, ca, cb):
    tp = ((d.y == 1) & (d[f'{b}|ref'] == 1)).to_numpy(); n = int(tp.sum())
    A = (d[f'{b}|{ca}'].to_numpy() == 0)[tp]; B = (d[f'{b}|{cb}'].to_numpy() == 0)[tp]; mg = d[f'{b}|margin'].to_numpy(float)[tp]
    pa, pb = (A.mean(), B.mean()) if n else (np.nan, np.nan); po = float((A == B).mean()) if n else np.nan; pe = pa * pb + (1 - pa) * (1 - pb)
    out = dict(detected=n, loss_A=float(pa), loss_B=float(pb), loss_rate=float((pa + pb) / 2), both_lost=float((A & B).mean()) if n else np.nan,
               phi=phi_of(A, B), kappa=(po - pe) / (1 - pe) if (n and pe < 1) else np.nan, logor_cont=logor_continuous(A, B, mg) if n else np.nan)
    for G in MARGIN_GROUPS:
        ph, w = phi_groups(A, B, margin_groups(mg, G)) if n else (np.array([np.nan]), np.array([0.0]))
        ok = ~np.isnan(ph); out[f'phiM{G}'] = wavg(ph, w, ok); out[f'cov{G}'] = float(w[ok].sum() / max(1, n))
        out[f'_g{G}'], out[f'_w{G}'] = ph, w          # kept in memory for common-support contrasts, never written to CSV
    return out

def common_support(s1, s2, G):
    # both phi on the SAME margin groups (those where both are defined), same weights; coverage = share of detected positives used
    g1, g2, w = s1[f'_g{G}'], s2[f'_g{G}'], s1[f'_w{G}']
    if len(g1) != len(g2): return np.nan, np.nan, 0.0
    ok = ~np.isnan(g1) & ~np.isnan(g2); return wavg(g1, w, ok), wavg(g2, w, ok), float(w[ok].sum() / max(1.0, w.sum()))

CS_METRICS = [f'csM{G}' for G in MARGIN_GROUPS]
METRICS = CS_METRICS + [f'phiM{G}' for G in MARGIN_GROUPS] + ['logor_cont', 'phi', 'kappa']
PRIMARY_METRIC = f'csM{PRIMARY_GROUPS}'            # phi within 5 margin groups, on the common support of the two compared pairs
ALLG_METRIC = f'phiM{PRIMARY_GROUPS}'              # same, each phi on its own defined groups (L2 definition; sensitivity)

def route_pairs(cols, b):
    have = lambda c: f'{b}|{c}' in cols
    R = {'shallower_indep': ('shallower|A', 'shallower|B'), 'shallower_same': ('shallower|A', 'shallower_same|B'),
         'feat_indep': ('feat|A', 'feat_indep|B'), 'feat_same': ('feat|A', 'feat_same|B'), 'retrain': ('re1', 're2')}
    return {r: p for r, p in R.items() if have(p[0]) and have(p[1])}

def thin_ks_of(cols, b):
    return sorted({int(m.group(1)) for c in cols for m in [re.match(rf'^{re.escape(b)}\|thin(\d+)\|A$', c)] if m}, reverse=True)

def admissible(rates, col):
    # budget eligibility uses VALIDATION alert rates only (never test labels or test alert rates); None = rule not applicable (L2 did not save them)
    if rates is None: return True
    v = rates.get(col); return v is not None and ALERT_WINDOW[0] <= v <= ALERT_WINDOW[1]

def unit_metrics(d, b, exclude_k=(), rates=None):
    cols = set(d.columns); out = {}
    ks = [k for k in thin_ks_of(cols, b) if k not in exclude_k]
    thin_all = [(k, pair_stats(d, b, f'thin{k}|A', f'thin{k}|B')) for k in ks]
    ok_k = {k: admissible(rates, f'thin{k}|A') and admissible(rates, f'thin{k}|B') for k in ks}
    for k, st in thin_all: st['budget_eligible'] = ok_k[k]; out[f'thin{k}'] = st
    thin = [(k, st) for k, st in thin_all if ok_k[k]]                 # only budget-eligible thinning configurations can be comparators
    excluded = ','.join(f'thin{k}' for k in ks if not ok_k[k])
    lr = np.array([st['loss_rate'] for _, st in thin]); order = np.argsort(lr)
    pairs = route_pairs(cols, b); routes = {r: pair_stats(d, b, ca, cb) for r, (ca, cb) in pairs.items()}; rt = routes.get('retrain')
    ref_ok = admissible(rates, 'ref'); alert_ok = {r: ref_ok and admissible(rates, ca) and admissible(rates, cb) for r, (ca, cb) in pairs.items()}
    for r, st in routes.items():
        ca, cb = pairs[r]
        st.update(rule_applied=rates is not None, val_alert_A=(rates or {}).get(ca, np.nan), val_alert_B=(rates or {}).get(cb, np.nan), val_alert_ref=(rates or {}).get('ref', np.nan),
                  alert_ok=alert_ok[r], retrain_alert_ok=alert_ok.get('retrain', False), thin_candidates=len(thin), thin_excluded=excluded)
        tol = max(MATCH_TOL_ABS, MATCH_TOL_REL * st['loss_rate']) if not np.isnan(st['loss_rate']) else np.nan
        if len(thin) and not np.isnan(st['loss_rate']):
            j = int(np.argmin(np.abs(lr - st['loss_rate']))); kk, tst = thin[j]; delta = float(st['loss_rate'] - tst['loss_rate'])
        else:
            kk, tst, delta = np.nan, None, np.nan
        reason = ('reference outside the validation alert window' if not ref_ok else 'route A or B outside the validation alert window' if not alert_ok[r]
                  else 'no budget-eligible thinning configuration' if tst is None else 'loss-rate difference above tolerance' if abs(delta) > tol else '')
        st.update(matched_k=kk, matched_thin_loss=(tst['loss_rate'] if tst is not None else np.nan), matched_delta=delta, tolerance=tol, eligible=reason == '', infeasible_reason=reason)
        for m in METRICS:
            if m.startswith('cs'): continue
            st[f'thin_{m}_nearest'] = tst[m] if tst is not None else np.nan; st[f'retrain_{m}'] = rt[m] if rt is not None else np.nan
        for G in MARGIN_GROUPS:
            st[f'csM{G}_vs_thin'], st[f'thin_csM{G}'], st[f'cs_cov{G}_thin'] = common_support(st, tst, G) if tst is not None else (np.nan, np.nan, np.nan)
            st[f'csM{G}_vs_retrain'], st[f'retrain_csM{G}'], st[f'cs_cov{G}_retrain'] = common_support(st, rt, G) if rt is not None else (np.nan, np.nan, np.nan)
        ys = np.array([thin[i][1][ALLG_METRIC] for i in order]) if len(thin) else np.array([]); xs = lr[order] if len(thin) else np.array([]); okv = ~np.isnan(ys)
        inside = okv.sum() >= 2 and xs[okv].min() <= st['loss_rate'] <= xs[okv].max()
        st[f'thin_{ALLG_METRIC}_interp'] = float(np.interp(st['loss_rate'], xs[okv], ys[okv])) if (inside and alert_ok[r]) else np.nan
        out[r] = st
    return out

def h1_diff(X, m):   # route minus thinning at the nearest observed loss rate
    return (X[f'{m}_vs_thin'] - X[f'thin_{m}']) if m.startswith('cs') else (X[m] - X[f'thin_{m}_nearest'])

def h2_diff(X, m):   # route minus full retraining
    return (X[f'{m}_vs_retrain'] - X[f'retrain_{m}']) if m.startswith('cs') else (X[m] - X[f'retrain_{m}'])

def val_rates(marks, b, unit_key='split'):
    # {unit_id: validation alert rate per decision column}; units without recorded rates are absent (rule not applicable)
    out = {}
    for m in marks or []:
        rates = (m.get(b) or {}).get('alert_rate_val')
        if rates: out[m[unit_key]] = rates
    return out

def per_unit_table(ROWS, blocks, unit_col='split', exclude_k=(), MARKS=None):
    rows = []
    for name, D in ROWS.items():
        for b in blocks:
            if f'{b}|ref' not in D: continue
            R = val_rates((MARKS or {}).get(name), b, unit_col)
            for s, d in D.groupby(unit_col):
                for unit, st in unit_metrics(d, b, exclude_k, R.get(s)).items():
                    rows.append(dict(dataset=name, block=b, unit_id=s, unit=unit, **{k: v for k, v in st.items() if not k.startswith('_')}))
    return pd.DataFrame(rows)

def contrasts(PER, NTT, block, routes, metrics=(PRIMARY_METRIC,), matching=('nearest',)):
    rows = []
    for name, g in PER[PER.block == block].groupby('dataset', sort=False):
        nt, ntr = NTT[name]
        for r in routes:
            if r not in set(g.unit): continue
            gr = g[g.unit == r].set_index('unit_id'); el = gr.eligible.astype(bool); n_el, n_all = int(el.sum()), len(el)
            for m in metrics:
                for how in matching:
                    if how == 'nearest':
                        x = h1_diff(gr, m)[el]; feasible = n_el >= MIN_ELIGIBLE * n_all
                        cov = gr.loc[el, f'cs_cov{m[3:]}_thin'].mean() if (m.startswith('cs') and n_el) else np.nan
                    else:
                        if m != ALLG_METRIC: continue
                        x = (gr[m] - gr[f'thin_{m}_interp'])[gr.alert_ok.astype(bool)]; feasible = x.notna().sum() >= MIN_ELIGIBLE * n_all; cov = np.nan
                    x = x.dropna(); mu, lo, hi = nadeau_bengio(x, nt, ntr)
                    rows.append(dict(dataset=name, block=block, hypothesis='H1', route=r, metric=m, matching=how, comparator='thinning', diff=mu, lo=lo, hi=hi,
                                     p=nb_p(x, nt, ntr) if feasible else np.nan, units=len(x), eligible_units=n_el, all_units=n_all, feasible=feasible,
                                     common_support_coverage=cov, route_loss=gr.loss_rate.mean(), mean_abs_delta=gr.loc[el, 'matched_delta'].abs().mean() if n_el else np.nan,
                                     matched_k=Counter(gr.loc[el, 'matched_k']).most_common(1)[0][0] if n_el else np.nan,
                                     infeasible_reasons='; '.join(f'{k}: {v}' for k, v in Counter(gr.loc[~el, 'infeasible_reason']).items())))
            if r != 'retrain' and gr[f'retrain_{ALLG_METRIC}'].notna().any():
                comp_loss = g[g.unit == 'retrain'].loss_rate.mean()
                for m in metrics:
                    okh2 = gr.alert_ok.astype(bool) & gr.retrain_alert_ok.astype(bool)
                    x = h2_diff(gr, m)[okh2].dropna(); mu, lo, hi = nadeau_bengio(x, nt, ntr)
                    rows.append(dict(dataset=name, block=block, hypothesis='H2', route=r, metric=m, matching='none', comparator='retraining', diff=mu, lo=lo, hi=hi,
                                     p=nb_p(x, nt, ntr) if okh2.sum() >= MIN_ELIGIBLE * len(okh2) else np.nan, units=len(x), feasible=bool(okh2.sum() >= MIN_ELIGIBLE * len(okh2)), route_loss=gr.loss_rate.mean(), comparator_loss=comp_loss,
                                     eligible_units=int(okh2.sum()), all_units=len(okh2),
                                     common_support_coverage=gr.loc[okh2, f'cs_cov{m[3:]}_retrain'].mean() if (m.startswith('cs') and okh2.any()) else np.nan))
    C = pd.DataFrame(rows)
    if len(C):
        C = holm_by(C, ['block', 'hypothesis', 'metric', 'matching', C.route.isin(PRIMARY_ROUTES)])
        C['supported'] = (C.p_holm < 0.05) & (C['diff'] > 0)
    return C

def load_rows(folder, prefix_glob, signature=None, key='split'):
    marks = []
    for p in sorted(folder.glob(prefix_glob + '.json')):
        m = json.loads(p.read_text())
        if signature is None or m.get('signature') == signature: marks.append((p, m))
    if not marks: return None, []
    D = pd.concat([pd.read_csv(p.with_name(p.stem + '_rows.csv.gz')) for p, _ in marks], ignore_index=True); return D, [m for _, m in marks]

# ---------------- stage A: audit of L2 ----------------
AUDIT = {}
l2 = PROJECT_HOME / 'results' / L2_RUN / 'splits'; l2v2 = PROJECT_HOME / 'results' / L2_PHYSIONET_V2_RUN / 'splits'
if MODE != 'SMOKE_TEST' and l2.exists():
    A_ROWS, A_NTT, A_SRC = {}, {}, {}
    for name in ['diabetes_130', 'support2', 'physionet_2012', 'gusto']:
        src = l2v2 if (name == 'physionet_2012' and l2v2.exists() and any(l2v2.glob('physionet_2012_split??.json'))) else l2
        D, mk = load_rows(src, f'{name}_split??')
        if D is None: continue
        A_ROWS[name], A_SRC[name] = D, src.parent.name
        A_NTT[name] = (np.mean([m['n_test'] for m in mk]), np.mean([m['n_train'] for m in mk]))
    print('Stage A sources:', A_SRC)
    print('NOTE: L2 did not save validation alert rates, so the validation alert-window rule cannot be applied in stage A (exploratory).')
    if 'physionet_2012' in A_SRC and A_SRC['physionet_2012'] == L2_RUN:
        print('WARNING: PhysioNet 2012 rows come from L2 v1 (4 columns, possibly two summaries of one measurement). Run the L2 v2 PhysioNet job to audit the corrected route.')
    # alert-rate and decision audit
    aud = []
    for name, D in A_ROWS.items():
        dec = [c for c in D.columns if '|' in c and not c.endswith('|margin')]
        bad = [c for c in dec if not set(pd.unique(D[c].dropna())) <= {0, 1}]
        if bad: raise RuntimeError(f'L2 {name}: non-binary decisions in {bad[:5]}')
        ar = D.groupby('split')[dec].mean()
        aud.append(dict(dataset=name, splits=D.split.nunique(), decision_columns=len(dec), min_alert_pct=round(100 * ar.min().min(), 2), max_alert_pct=round(100 * ar.max().max(), 2),
                        columns_outside_6_14pct=int(((ar < 0.06) | (ar > 0.14)).any().sum())))
    AUDIT['alerts'] = pd.DataFrame(aud); display(AUDIT['alerts'])
    A_PER = per_unit_table(A_ROWS, ['T', 'U']); A_PER.to_csv(OUT / 'audit_L2' / 'L2_reproducibility_per_split_recomputed.csv', index=False)
    A_C = pd.concat([contrasts(A_PER, A_NTT, b, PRIMARY_ROUTES + ['feat_same'], METRICS, ('nearest', 'interp')) for b in ['T', 'U'] if (A_PER.block == b).any()], ignore_index=True)
    # L2 had k = 64 (complementary halves); rerun nearest matching without it
    A_PER64 = per_unit_table(A_ROWS, ['T'], exclude_k=(64,))
    A_C64 = contrasts(A_PER64, A_NTT, 'T', PRIMARY_ROUTES, (PRIMARY_METRIC,), ('nearest',)).query("hypothesis == 'H1'").assign(matching='nearest_without_k64')
    A_C = pd.concat([A_C, A_C64], ignore_index=True); A_C.to_csv(OUT / 'audit_L2' / 'L2_AUDIT_contrasts.csv', index=False)
    AUDIT['contrasts'] = A_C
    show = A_C[(A_C.block == 'T') & (A_C.route.isin(PRIMARY_ROUTES))]
    print('\nSTAGE A (EXPLORATORY: same data that generated the hypotheses) · tuned reference · difference [95% CI] (*: Holm < 0.05, positive)')
    t = show.assign(cell=[fmt((a, l, h)) + (' *' if s else '') + ('' if f else ' (infeasible)') for a, l, h, s, f in zip(show['diff'], show.lo, show.hi, show.supported, show.feasible)])
    display(t.pivot_table(index=['hypothesis', 'route', 'metric', 'matching'], columns='dataset', values='cell', aggfunc='first'))
    el = A_PER[(A_PER.block == 'T') & A_PER.unit.isin(PRIMARY_ROUTES)].groupby(['dataset', 'unit']).agg(eligible=('eligible', 'mean'), mean_abs_delta=('matched_delta', lambda v: v.abs().mean()),
              own_cov5=('cov5', 'mean'), common_cov5_vs_thin=('cs_cov5_thin', 'mean'), common_cov5_vs_retrain=('cs_cov5_retrain', 'mean'))
    print('\nMatching quality and coverage (share of detected positives in margin groups where phi is defined: own groups, and common support with each comparator):'); display(el.round(3))
else:
    print('Stage A skipped (smoke test, or L2 results not found on the Drive):', l2)
""")

# =====================================================================================================================
md(r"""
## 3 · Étape B — entraînement sur de nouveaux découpages

Par découpage et par référence : forêt de référence (128 arbres) ; réduction d'arbres A/B (sous-ensembles disjoints, 14 tailles de 48 à 2 arbres) ; **profondeur réduite** A, B « même profondeur, autre graine » et B « réglage refait » ; **4 variables cliniques** A, B « même ensemble, autre graine » et B « sélection refaite » (permutation sur la validation rééchantillonnée, une variable = toutes ses colonnes) ; **régression logistique réglée** (C choisi sur la validation) ; 2 forêts ré-entraînées (plancher).
Seuils : quantile 90 % des scores de **validation** (10 % d'alertes). Les égalités au seuil sont comptées. Aucune donnée de test n'intervient dans un choix : la fonction de sélection ne reçoit que l'apprentissage et la validation.
Contrôles automatiques : fuite de patients, décisions binaires, taux d'alerte de validation ≥ budget, taux d'alerte de test dans [2 %, 40 %] (au-delà : erreur de code ; les écarts plus modestes, dus aux égalités de scores, sont comptés dans `CHECK_thresholds_and_ties.csv`).
""")

code(r"""
def fprob(m, Xm):
    return tree_probabilities(m, Xm).mean(0) if hasattr(m, 'estimators_') else m.predict_proba(Xm)[:, 1]

def base_of(c): return re.sub(r'__(last|mean)$', '', str(c))
def columns_of(X, names): return [c for n in names for c in X.columns if base_of(c) == n]

def perm_rank(model, prep, Xv, yv, rng):
    base = roc_auc_score(yv, fprob(model, prep.transform(Xv).astype(np.float32))); drop, groups = {}, {}
    for c in Xv.columns: groups.setdefault(base_of(c), []).append(c)
    for g, cs in groups.items():
        Xp = Xv.copy(); idx = rng.permutation(len(Xp))
        for c in cs: Xp[c] = Xp[c].to_numpy()[idx]
        drop[g] = base - roc_auc_score(yv, fprob(model, prep.transform(Xp).astype(np.float32)))
    return sorted(drop, key=drop.get, reverse=True)

def tune_depth(Xtr, ytr, Xva, yva, seed):
    auc = {}
    for d in DEPTH_GRID:
        m = fit_forest(Xtr, ytr, d, seed, TUNE_TREES); auc[d] = round(float(roc_auc_score(yva, fprob(m, Xva))), 4); del m
    best = max(auc.values()); return min([d for d in auc if auc[d] == best], key=lambda d: 10 ** 6 if d is None else d), auc

def tune_logistic(Xtr, ytr, Xva, yva):
    auc = {}
    for C in LOGISTIC_C_GRID:
        auc[C] = round(float(roc_auc_score(yva, LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr).predict_proba(Xva)[:, 1])), 4)
    best = max(auc.values()); C = min(c for c in auc if auc[c] == best); return LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr), C, auc

def cost3(model, Xte, n_vars, trees=None):
    # serialized size, nodes, median CPU latency over 3 passes (ms per 1000 rows), clinical measurements needed
    est = (model.estimators_[:trees] if trees else model.estimators_) if hasattr(model, 'estimators_') else None
    lat = []
    for _ in range(3):
        t0 = time.perf_counter()
        if est is not None: _ = np.mean([t.predict_proba(Xte)[:, 1] for t in est], axis=0)
        else: _ = model.predict_proba(Xte)
        lat.append(1e6 * (time.perf_counter() - t0) / len(Xte))
    return dict(nodes=int(sum(t.tree_.node_count for t in est)) if est is not None else int(model.coef_.size + 1),
                bytes=int(sum(len(pickle.dumps(t, protocol=5)) for t in est)) if est is not None else int(len(pickle.dumps(model, protocol=5))),
                ms_per_1000_rows=round(float(np.median(lat)), 3), clinical_variables=int(n_vars))

SCORED = ['ref', 'thin16|A', 'thin4|A', 'shallower|A', 'feat|A', 'logistic|A', 're1']

def train_block(tag, X, y, tr, va, te, seed, tuned, strict=True):
    prep = make_preprocessor(X.iloc[tr]).fit(X.iloc[tr])
    Xtr, Xva, Xte = [prep.transform(X.iloc[i]).astype(np.float32) for i in (tr, va, te)]
    ytr, yva = y[tr], y[va]; cols, info = {}, dict(costs={}, alert_rate={}, alert_rate_val={}, ties={})
    def record(col, sv, st):
        sv, st = np.asarray(sv, float), np.asarray(st, float); thr = float(np.quantile(sv, 1 - BUDGET)); a = (st >= thr).astype(np.int8)
        av = float((sv >= thr).mean()); at = float(a.mean())
        if not (av >= BUDGET - 1.0 / len(sv)): raise RuntimeError(f'{tag}|{col}: validation alert rate {av:.4f} below the budget')
        if strict and not (0.02 <= at <= 0.40): raise RuntimeError(f'{tag}|{col}: test alert rate {at:.3f} outside [0.02, 0.40]: incoherent decisions')
        cols[f'{tag}|{col}'] = a; info['alert_rate'][col] = at; info['alert_rate_val'][col] = av
        info['ties'][col] = dict(val_at_threshold=int(np.isclose(sv, thr, rtol=0, atol=1e-9).sum()), test_at_threshold=int(np.isclose(st, thr, rtol=0, atol=1e-9).sum()))
        if col in SCORED: cols[f'{tag}|score|{col}'] = np.round(st, 6).astype(np.float32)
        return thr
    if tuned:
        depth, auc = tune_depth(Xtr, ytr, Xva, yva, seed + 900)
        boot = np.random.default_rng(seed + 37).integers(0, len(va), len(va))
        depth_B, _ = tune_depth(Xtr, ytr, Xva[boot], yva[boot], seed + 950)
        sh_A = max(2, depth // 2) if depth else 8; sh_B = max(2, depth_B // 2) if depth_B else 8
        info.update(depth=depth, depth_B=depth_B, tuning_auroc={str(k): v for k, v in auc.items()})
    else:
        depth, sh_A, sh_B = None, 8, 8
    info.update(shallow_A=sh_A, shallow_B=sh_B)
    n_clin = len({base_of(c) for c in X.columns})
    rf = fit_forest(Xtr, ytr, depth, seed); info['costs']['ref'] = cost3(rf, Xte, n_clin)
    for k in [16, 4]: info['costs'][f'thin{k}'] = cost3(rf, Xte, n_clin, k)
    Tva, Tte = tree_probabilities(rf, Xva), tree_probabilities(rf, Xte)
    thr = record('ref', Tva.mean(0), Tte.mean(0)); cols[f'{tag}|margin'] = np.round(Tte.mean(0).astype(float) - thr, 6)
    for k in THIN_KS:
        record(f'thin{k}|A', Tva[:k].mean(0), Tte[:k].mean(0)); record(f'thin{k}|B', Tva[k:2 * k].mean(0), Tte[k:2 * k].mean(0))
    del Tva, Tte
    order_A = perm_rank(rf, prep, X.iloc[va], yva, np.random.default_rng(seed + 17)); del rf; gc.collect()
    re1 = fit_forest(Xtr, ytr, depth, seed + 100); record('re1', fprob(re1, Xva), fprob(re1, Xte))
    boot = np.random.default_rng(seed + 29).integers(0, len(va), len(va))
    order_B = perm_rank(re1, prep, X.iloc[va].iloc[boot], yva[boot], np.random.default_rng(seed + 31)); del re1
    re2 = fit_forest(Xtr, ytr, depth, seed + 200); record('re2', fprob(re2, Xva), fprob(re2, Xte)); del re2
    for col, d_, sd in (('shallower|A', sh_A, 7000), ('shallower_same|B', sh_A, 7500), ('shallower|B', sh_B, 8000)):
        m = fit_forest(Xtr, ytr, d_, seed + sd); record(col, fprob(m, Xva), fprob(m, Xte))
        if col == 'shallower|A': info['costs']['shallower'] = cost3(m, Xte, n_clin)
        del m
    nf = min(N_FEAT, len(order_A) - 1); info.update(feat_A=order_A[:nf], feat_B=order_B[:nf])
    for col, names, sd in (('feat|A', order_A[:nf], 5000), ('feat_same|B', order_A[:nf], 6000), ('feat_indep|B', order_B[:nf], 6500)):
        vars_ = columns_of(X, names); assert len({base_of(c) for c in vars_}) == nf, f'{col}: {vars_} are not {nf} distinct clinical variables'
        p2 = make_preprocessor(X.iloc[tr][vars_]).fit(X.iloc[tr][vars_])
        a_, b_, c_ = [p2.transform(X.iloc[i][vars_]).astype(np.float32) for i in (tr, va, te)]
        m = fit_forest(a_, ytr, depth, seed + sd); record(col, fprob(m, b_), fprob(m, c_))
        if col == 'feat|A': info['costs']['feat'] = cost3(m, c_, nf)
        del m
    lr, C, lauc = tune_logistic(Xtr, ytr, Xva, yva); info.update(logistic_C=C, logistic_val_auroc={str(k): v for k, v in lauc.items()})
    record('logistic|A', lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]); info['costs']['logistic'] = cost3(lr, Xte, n_clin)
    gc.collect(); return cols, info

def save(path_rows, path_json, df, info):
    tmp = path_rows.with_name(path_rows.name + '.part'); df.to_csv(tmp, index=False, compression='gzip'); tmp.replace(path_rows)
    tmp = path_json.with_suffix('.part'); tmp.write_text(json.dumps(info, default=str)); tmp.replace(path_json)

def done(path_rows, path_json):
    if path_json.exists() and path_rows.exists():
        try: return json.loads(path_json.read_text()).get('signature') == SIGNATURE
        except Exception: return False
    return False

def run_split(name, s):
    rows_f, js = OUT / 'splits' / f'{name}_split{s:02d}_rows.csv.gz', OUT / 'splits' / f'{name}_split{s:02d}.json'
    if done(rows_f, js): return 'resumed'
    t0 = time.time(); X, y, groups, meta = DATA[name]; seed = SPLIT_SEED_BASE + 37 * s
    tr, va, te = grouped_split(y, groups, seed)
    df = pd.DataFrame({'split': s, 'row': te, 'y': y[te]})
    info = dict(signature=SIGNATURE, dataset=name, split=s, seed=seed, n_train=len(tr), n_val=len(va), n_test=len(te),
                test_rows_sha=hashlib.sha256(np.sort(te).tobytes()).hexdigest()[:16])
    for b in BLOCKS:
        c, i = train_block(b, X, y, tr, va, te, seed, tuned=(b == 'T'))
        for k, v in c.items(): df[k] = v
        info[b] = i
    info['seconds'] = round(time.time() - t0, 1); save(rows_f, js, df, info)
    return f"saved in {info['seconds']} s | depth {info['T']['depth']} (B {info['T']['depth_B']}) | logistic C {info['T']['logistic_C']} | same 4 variables in A and B: {set(info['T']['feat_A']) == set(info['T']['feat_B'])}"

for name in DATA:
    for s in range(N_SPLITS):
        print(f'{name} split {s + 1:02d}/{N_SPLITS}: {run_split(name, s)}', flush=True)
print('ALL SPLITS COMPLETE ->', OUT / 'splits')
""")

# =====================================================================================================================
md(r"""
## 4 · GUSTO-I : groupes géographiques exclus (validation géographique interne)

`regl` (16 modalités) est le codage régional de la version de GUSTO-I distribuée avec *Clinical Prediction Models* (Steyerberg) ; le libellé de chaque modalité n'est pas documenté dans la copie publique `predtools`. Chaque groupe est exclu à tour de rôle : réglage, sélection, seuils et apprentissage n'utilisent que les autres groupes. **Les populations d'apprentissage se recouvrent d'une région à l'autre : ce ne sont pas des études externes indépendantes.** Unité d'inférence = la région : tableau région par région, test exact des signes et test de Wilcoxon (pas de correction de Nadeau–Bengio, conçue pour des découpages aléatoires répétés).
""")

code(r"""
def region_labels(name):
    if name == 'gusto':
        reg = pd.read_csv(RAW / 'gusto_predtools.csv')['regl'].to_numpy(float)
        assert len(reg) == len(DATA['gusto'][1]), 'region column does not match the loaded GUSTO-I data'; return reg
    if name == 'synthetic': return np.asarray(SYNTH_REGIONS, float)
    return None

REGION_DS = next((n for n in ['gusto', 'synthetic'] if n in DATA), None) if RUN_GUSTO_REGIONS else None
REGIONS = []
if REGION_DS:
    Xg, yg, gg, mg = DATA[REGION_DS]; reg = region_labels(REGION_DS)
    REGIONS = sorted(int(r) for r in pd.unique(reg[~np.isnan(reg)]))
    if MAX_REGIONS: REGIONS = REGIONS[:MAX_REGIONS]
    for r in REGIONS:
        rows_f, js = OUT / 'regions' / f'{REGION_DS}_region{r:02d}_rows.csv.gz', OUT / 'regions' / f'{REGION_DS}_region{r:02d}.json'
        if done(rows_f, js): print(f'region {r:02d}: resumed'); continue
        t0 = time.time(); seed = REGION_SEED_BASE + 37 * r
        te = np.where(reg == r)[0]; src = np.where(reg != r)[0]
        rng = np.random.default_rng(seed); src = src[rng.permutation(len(src))]; nva = int(round(0.1875 * len(src)))
        va, tr = np.sort(src[:nva]), np.sort(src[nva:])
        assert set(gg[te]).isdisjoint(set(gg[tr])) and set(gg[te]).isdisjoint(set(gg[va])), 'PATIENT LEAKAGE across regions'
        df = pd.DataFrame({'region': r, 'row': te, 'y': yg[te]})
        c, i = train_block('R', Xg, yg, tr, va, te, seed, tuned=True, strict=False)
        for k, v in c.items(): df[k] = v
        info = dict(signature=SIGNATURE, region=r, seed=seed, n_train=len(tr), n_val=len(va), n_test=len(te), events_test=int(yg[te].sum()), R=i, seconds=round(time.time() - t0, 1))
        save(rows_f, js, df, info)
        print(f"region {r:02d}: {len(te)} patients, {int(yg[te].sum())} events | {info['seconds']} s | alert rate in the held-out region {100 * i['alert_rate']['ref']:.1f}%", flush=True)
else:
    print('Region validation not run.')
""")

# =====================================================================================================================
md(r"""
## 5 · H1 et H2 : reproductibilité à taux de perte égal, au-delà du ré-entraînement

Unité = découpage. Pour chaque voie, la réduction d'arbres de comparaison est le **k observé dont le taux de perte est le plus proche** ; le découpage n'est éligible que si l'écart est ≤ max(2 points, 20 % du taux de la voie). Un contraste n'est testé que si ≥ 2/3 des découpages sont éligibles (sinon : *infaisable*, rapporté). **Règle du budget d'alertes (validation uniquement)** : seuils et décisions inchangés, pas de départage aléatoire des égalités. Un modèle n'est un comparateur équitable à 10 % que si son taux d'alerte de **validation** est entre 9 % et 11 %. Réduction d'arbres : A **et** B éligibles ; le k le plus proche est choisi **parmi les configurations éligibles seulement**, sans repli. Voie : référence, A et B éligibles, sinon le découpage est *infaisable* pour H1 et H2 (jamais remplacé par zéro). H2 exige aussi les deux forêts ré-entraînées éligibles. Les taux d'alerte de test restent des résultats. Audit : `AUDIT_alert_budget_validation.csv`, `AUDIT_matching_and_infeasibility.csv`. Interpolation = sensibilité, **sans extrapolation**. Le conditionnement sur la marge est répété avec 5 (principal), 10 et 20 groupes et avec la marge continue (log odds ratio conditionnel).

**Support commun (analyse principale).** Dans un groupe de marge où personne n'est perdu, φ n'est pas défini ; deux voies peuvent donc garder des groupes différents. Chaque contraste principal compare les deux φ **sur les mêmes groupes** (ceux où les deux sont définis), avec les mêmes poids. La couverture de ce support commun est rapportée ; la version « chaque φ sur ses propres groupes » (définition de L2) est gardée en sensibilité.

Décomposition : *même configuration, autre graine* (réalisation aléatoire seule) vs *processus refait* (réalisation + re-sélection) vs *ré-entraînement complet* (réalisation à pleine capacité) ; la différence entre φ brut et φ|marge mesure la part expliquée par la marge.
""")

code(r"""
ROWS, MARK = {}, {}
for name in DATA:
    D, mk = load_rows(OUT / 'splits', f'{name}_split??', SIGNATURE)
    if D is not None: ROWS[name], MARK[name] = D, mk
assert ROWS, 'No completed split yet.'
for name, D in ROWS.items():   # integrity: the same test rows must never appear in training of the same split (checked at split time); decisions are binary
    dec = [c for c in D.columns if '|' in c and '|score|' not in c and not c.endswith('|margin')]
    assert all(set(pd.unique(D[c])) <= {0, 1} for c in dec), f'{name}: non-binary decisions'
NTT = {n: (np.mean([m['n_test'] for m in MARK[n]]), np.mean([m['n_train'] for m in MARK[n]])) for n in ROWS}

PER = per_unit_table(ROWS, BLOCKS, MARKS=MARK); PER.to_csv(OUT / 'reproducibility_per_split.csv', index=False)
CON = pd.concat([contrasts(PER, NTT, b, PRIMARY_ROUTES + ['shallower_same', 'feat_same'], METRICS, ('nearest', 'interp')) for b in BLOCKS], ignore_index=True)
CON.to_csv(OUT / 'CONTRASTS_H1_H2_all_metrics.csv', index=False)

def cellfmt(g):
    return [fmt((a, l, h)) + (' *' if s else '') + ('' if f else ' (infeasible)') for a, l, h, s, f in zip(g['diff'], g.lo, g.hi, g.supported, g.feasible)]

PRIM = CON[(CON.block == 'T') & CON.route.isin(PRIMARY_ROUTES) & (CON.metric == PRIMARY_METRIC) & CON.matching.isin(['nearest', 'none'])].copy()
print('PRIMARY HYPOTHESES H1 and H2 · tuned reference · phi within 5 margin groups · difference [95% CI] · * = Holm-adjusted p < 0.05, positive')
display(PRIM.assign(cell=cellfmt(PRIM), p_holm_=PRIM.p_holm.map(pv)).pivot_table(index=['hypothesis', 'route'], columns='dataset', values='cell', aggfunc='first'))
print('\nEligible splits (budget rule + loss-rate tolerance), mean |loss-rate difference| among eligible splits, reasons for infeasibility:')
display(PRIM[['dataset', 'hypothesis', 'route', 'eligible_units', 'all_units', 'feasible', 'mean_abs_delta', 'matched_k', 'route_loss', 'infeasible_reasons']].round(3).reset_index(drop=True))
# ---- budget-eligibility audit (validation alert rates decide; test alert rates are reported as outcomes only)
AL = []
for name in MARK:
    for m in MARK[name]:
        for b in BLOCKS:
            i_ = m[b]
            for col, v in i_['alert_rate_val'].items():
                AL.append(dict(dataset=name, block=b, split=m['split'], column=col, val_alert=v, test_alert_outcome=i_['alert_rate'][col],
                               val_ties_at_threshold=i_['ties'][col]['val_at_threshold'], test_ties_at_threshold=i_['ties'][col]['test_at_threshold'],
                               budget_eligible=ALERT_WINDOW[0] <= v <= ALERT_WINDOW[1]))
AL = pd.DataFrame(AL); AL.to_csv(OUT / 'AUDIT_alert_budget_validation.csv', index=False)
MA = PER[PER.unit.isin(list(route_pairs(set(ROWS[next(iter(ROWS))].columns), 'T')))][['dataset', 'block', 'unit_id', 'unit', 'val_alert_ref', 'val_alert_A', 'val_alert_B', 'alert_ok',
        'thin_candidates', 'thin_excluded', 'loss_rate', 'matched_k', 'matched_thin_loss', 'matched_delta', 'tolerance', 'eligible', 'infeasible_reason', 'retrain_alert_ok']]
MA.rename(columns={'unit': 'route', 'unit_id': 'split', 'loss_rate': 'route_loss_rate'}).to_csv(OUT / 'AUDIT_matching_and_infeasibility.csv', index=False)
print(f'\nALERT-BUDGET RULE: a model is a fair comparator only if its VALIDATION alert rate is within {ALERT_WINDOW[0]:.0%}-{ALERT_WINDOW[1]:.0%}. Thresholds and decisions are unchanged.')
ex = AL[~AL.budget_eligible]
print('Configurations outside the window (count of split x block):'); display(ex.groupby(['dataset', 'block', 'column']).size().rename('splits').reset_index() if len(ex) else 'none')
print('Infeasible units for the primary routes (tuned reference) and reasons:')
inf = MA[(MA.block == 'T') & MA.unit.isin(PRIMARY_ROUTES) & ~MA.eligible.astype(bool)]
display(inf.groupby(['dataset', 'unit', 'infeasible_reason']).size().rename('splits').reset_index() if len(inf) else 'none')
print('\nCOMMON SUPPORT: share of detected positives in margin groups where BOTH compared phi are defined (the primary contrasts use only these groups):')
display(PRIM.pivot_table(index=['hypothesis', 'route'], columns='dataset', values='common_support_coverage').round(3))

print('\nROBUSTNESS of H1/H2 (same contrasts; sign and Holm per metric/matching/block):')
ROB = CON[CON.route.isin(PRIMARY_ROUTES)].copy()
display(ROB.assign(cell=cellfmt(ROB)).pivot_table(index=['block', 'hypothesis', 'route', 'metric', 'matching'], columns='dataset', values='cell', aggfunc='first'))

# decomposition table (block T): raw phi, phi|margin, share explained by the margin, coverage
DEC = PER[(PER.block == 'T') & PER.unit.isin(['retrain', 'shallower_same', 'shallower_indep', 'feat_same', 'feat_indep', 'thin16', 'thin4'])]
DEC = DEC.groupby(['dataset', 'unit']).agg(loss_rate=('loss_rate', 'mean'), both_lost=('both_lost', 'mean'), phi_raw=('phi', 'mean'), phi_margin5=('phiM5', 'mean'),
                                           phi_margin10=('phiM10', 'mean'), phi_margin20=('phiM20', 'mean'), logOR_continuous=('logor_cont', 'mean'),
                                           coverage5=('cov5', 'mean'), coverage20=('cov20', 'mean')).reset_index()
DEC['explained_by_margin'] = DEC.phi_raw - DEC.phi_margin5; DEC.to_csv(OUT / 'DECOMPOSITION_sources_of_reproducibility.csv', index=False)
print('\nSOURCES OF REPRODUCIBILITY (tuned reference, means over splits). same = fixed configuration, other seed; indep = whole selection process repeated:')
display(DEC.round(3))
""")

# =====================================================================================================================
md(r"""
## 6 · GUSTO-I par région, et H3 : les pertes ont-elles une structure clinique au-delà de la marge et du ré-entraînement ?

**H3.** Même boosting, ajusté croisé par moitiés de patients (un patient n'est jamais dans la moitié d'ajustement et d'évaluation), deux entrées : marge seule ou marge + toutes les variables. Cible principale : « perdu par la version A » ; secondaire : « perdu par A **et** B » (perte récurrente). Contraste par découpage : gain(voie) − gain(ré-entraînement).
""")

code(r"""
# ---------------- regions
REG = pd.DataFrame()
if REGIONS:
    DR, mkr = load_rows(OUT / 'regions', f'{REGION_DS}_region??', SIGNATURE)
    if DR is not None:
        RPER = per_unit_table({REGION_DS: DR}, ['R'], unit_col='region', MARKS={REGION_DS: mkr}); RPER.to_csv(OUT / 'regions_per_region.csv', index=False)
        rows = []
        for r in PRIMARY_ROUTES:
            g = RPER[RPER.unit == r].set_index('unit_id')
            for lab, x in [('H1 vs thinning (nearest k)', h1_diff(g, PRIMARY_METRIC)[g.eligible.astype(bool)]), ('H2 vs retraining', h2_diff(g, PRIMARY_METRIC)[g.alert_ok.astype(bool) & g.retrain_alert_ok.astype(bool)])]:
                x = x.dropna(); pos = int((x > 0).sum()); n_ = len(x)
                rows.append(dict(route=r, contrast=lab, regions=n_, positive=pos, median=float(x.median()) if n_ else np.nan, mean=float(x.mean()) if n_ else np.nan,
                                 min=float(x.min()) if n_ else np.nan, max=float(x.max()) if n_ else np.nan,
                                 sign_test_p=float(stats.binomtest(pos, n_, 0.5).pvalue) if n_ else np.nan,
                                 wilcoxon_p=float(stats.wilcoxon(x).pvalue) if n_ >= 6 and (x != 0).any() else np.nan))
        REG = pd.DataFrame(rows); REG.to_csv(OUT / 'REGIONS_contrasts.csv', index=False)
        print(f'{REGION_DS}: {DR.region.nunique()} held-out regions. Unit = region; exact sign test and Wilcoxon signed-rank test across regions.')
        print('Training populations overlap between regions, so these tests are descriptive of consistency, not independent replications.')
        display(REG.round(3))
        per_reg = RPER[RPER.unit.isin(PRIMARY_ROUTES)].assign(H1=lambda t: h1_diff(t, PRIMARY_METRIC), H2=lambda t: h2_diff(t, PRIMARY_METRIC))
        print('Per region (primary metric):'); display(per_reg.pivot_table(index='unit_id', columns='unit', values=['H1', 'H2', 'detected']).round(2))
        print('regions with < 50 detected positives:', int((RPER[RPER.unit == 'retrain'].detected < 50).sum()))

# ---------------- H3: predictability beyond the margin, compared with retraining
""" + FEATFRAME + r"""
def cross_fit(F, target, h, cat):
    p = np.zeros(len(target))
    for k in (0, 1):
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                            categorical_features=cat or None, random_state=0).fit(F[h == k], target[h == k])
        p[h != k] = gb.predict_proba(F[h != k])[:, 1]
    return p

H3_TARGETS = {'shallower_indep': ('shallower|A', 'shallower|B'), 'feat_indep': ('feat|A', 'feat_indep|B'), 'logistic': ('logistic|A', None),
              'thin16': ('thin16|A', 'thin16|B'), 'retrain': ('re1', 're2')}
PRED_SPLIT = []
for name, D in ROWS.items():
    X, y, groups, meta = DATA[name]
    half = np.array([zlib.crc32(str(p).encode()) % 2 for p in groups[D.row.to_numpy()]])
    keep = ((D.y == 1) & (D['T|ref'] == 1)).to_numpy(); T = D[keep].reset_index(drop=True); h = half[keep]
    F, cat = feature_frame(X, T.row.to_numpy(), T['T|margin'])
    for route, (ca, cb) in H3_TARGETS.items():
        for kind in ['lost_by_A', 'recurrent']:
            if kind == 'recurrent' and cb is None: continue
            tgt = (T[f'T|{ca}'] == 0).to_numpy(int) if kind == 'lost_by_A' else ((T[f'T|{ca}'] == 0) & (T[f'T|{cb}'] == 0)).to_numpy(int)
            if any((h == k).sum() < 50 or tgt[h == k].min() == tgt[h == k].max() for k in (0, 1)): continue
            p0, p1 = cross_fit(F[['margin']], tgt, h, None), cross_fit(F, tgt, h, cat)
            for s in sorted(T.split.unique()):
                m = (T.split == s).to_numpy()
                if m.sum() < 10 or tgt[m].min() == tgt[m].max(): continue
                PRED_SPLIT.append(dict(dataset=name, route=route, target=kind, split=s, auc0=roc_auc_score(tgt[m], p0[m]), auc1=roc_auc_score(tgt[m], p1[m]), events=int(tgt[m].sum())))
PRED_SPLIT = pd.DataFrame(PRED_SPLIT, columns=['dataset', 'route', 'target', 'split', 'auc0', 'auc1', 'events']); PRED_SPLIT['gain'] = PRED_SPLIT.auc1 - PRED_SPLIT.auc0
PRED_SPLIT.to_csv(OUT / 'PREDICTABILITY_per_split.csv', index=False)
H3 = []
for (name, kind), g in PRED_SPLIT.groupby(['dataset', 'target'], sort=False):
    nt, ntr = NTT[name]; w = g.pivot(index='split', columns='route', values='gain')
    for r in w.columns:
        mu, lo, hi = nadeau_bengio(w[r], nt, ntr)
        H3.append(dict(dataset=name, target=kind, route=r, comparison='gain > 0', diff=mu, lo=lo, hi=hi, p=nb_p(w[r], nt, ntr), units=int(w[r].notna().sum())))
        if r != 'retrain' and 'retrain' in w:
            x = (w[r] - w['retrain']).dropna(); mu, lo, hi = nadeau_bengio(x, nt, ntr)
            H3.append(dict(dataset=name, target=kind, route=r, comparison='gain(route) - gain(retraining)', diff=mu, lo=lo, hi=hi, p=nb_p(x, nt, ntr), units=len(x)))
H3 = pd.DataFrame(H3, columns=['dataset', 'target', 'route', 'comparison', 'diff', 'lo', 'hi', 'p', 'units'])
if not len(H3): H3['supported'] = pd.Series(dtype=bool); print('H3 not estimable (too few lost patients per half).')
if len(H3):
    H3 = holm_by(H3, ['target', 'comparison', H3.route.isin(PRIMARY_ROUTES)]); H3['supported'] = (H3.p_holm < 0.05) & (H3['diff'] > 0)
    H3.to_csv(OUT / 'H3_predictability_contrasts.csv', index=False)
    print('H3 (primary target: lost by version A) · AUROC gain of margin + variables over margin only · * = Holm < 0.05, positive')
    t = H3.assign(cell=[fmt((a, l, hh), 3) + (' *' if s else '') for a, l, hh, s in zip(H3['diff'], H3.lo, H3.hi, H3.supported)])
    display(t.pivot_table(index=['target', 'comparison', 'route'], columns='dataset', values='cell', aggfunc='first'))
""")

# =====================================================================================================================
md(r"""
## 7 · Qui est perdu ? Caractérisation clinique des pertes récurrentes (sous-groupes pré-spécifiés)

Pour chaque sous-groupe : événements, **sensibilité de la référence** (erreurs déjà présentes), pertes **nouvelles** par la voie (pour 100 événements du sous-groupe), et **pertes récurrentes** (perdus par A et B ; pour la logistique, déterministe, perdu par A). L'enrichissement est mesuré par **observé / attendu** : l'attendu vient du taux de perte récurrente dans les déciles de marge de la référence du même découpage (tous sous-groupes confondus). log(O/A) > 0 = sous-groupe sur-représenté **à marge égale**. On compare chaque voie au ré-entraînement (même calcul). Holm dans chaque dataset × voie. Transfert : même calcul sur les régions GUSTO-I exclues.
On ne parle ni d'équité ni de sécurité des patients sur cette seule base.
""")

code(r"""
CHAR_ROUTES = {'shallower_indep': ('shallower|A', 'shallower|B'), 'feat_indep': ('feat|A', 'feat_indep|B'), 'logistic': ('logistic|A', 'logistic|A'),
               'thin16': ('thin16|A', 'thin16|B'), 'retrain': ('re1', 're2')}

def char_unit(d, b, labels, var):
    y = (d.y == 1).to_numpy(); ref = (d[f'{b}|ref'] == 1).to_numpy(); tp = y & ref; lab = labels[var][d.row.to_numpy()]
    q = np.full(len(d), -1); q[tp] = margin_groups(d[f'{b}|margin'].to_numpy(float)[tp], 10)
    out = []
    for r, (ca, cb) in CHAR_ROUTES.items():
        if f'{b}|{ca}' not in d or f'{b}|{cb}' not in d: continue
        la = (d[f'{b}|{ca}'] == 0).to_numpy(); rec = tp & la & (d[f'{b}|{cb}'] == 0).to_numpy()
        rate = pd.Series(rec[tp]).groupby(q[tp]).mean(); expct = np.zeros(len(d)); expct[tp] = rate.reindex(q[tp]).to_numpy()
        for L in np.unique(lab):
            ev = y & (lab == L); det = tp & (lab == L)
            out.append(dict(route=r, variable=var, level=L, events=int(ev.sum()), detected=int(det.sum()), ref_sensitivity=float(ref[ev].mean()) if ev.sum() else np.nan,
                            new_losses_per100=100 * float((la & det).sum()) / max(1, ev.sum()), recurrent_rate=float(rec[det].mean()) if det.sum() else np.nan,
                            O=float(rec[det].sum()), E=float(expct[det].sum()), logOE=float(np.log((rec[det].sum() + 0.5) / (expct[det].sum() + 0.5)))))
    return out

CH = []
for name, D in ROWS.items():
    for var in SUBGROUPS[name]:
        for s, d in D.groupby('split'):
            for r in char_unit(d, 'T', SUBGROUPS[name], var): CH.append(dict(dataset=name, split=s, **r))
CH = pd.DataFrame(CH); CH.to_csv(OUT / 'CLINICAL_subgroups_per_split.csv', index=False)
CS = []
for (name, var, L), g in CH.groupby(['dataset', 'variable', 'level'], sort=False):
    nt, ntr = NTT[name]; w = g.pivot(index='split', columns='route', values='logOE'); base = g[g.route == 'retrain']
    for r in w.columns:
        gr = g[g.route == r]; mu, lo, hi = nadeau_bengio(w[r], nt, ntr)
        row = dict(dataset=name, variable=var, level=L, route=r, events_per_split=gr.events.mean(), detected_per_split=gr.detected.mean(), ref_sensitivity=gr.ref_sensitivity.mean(),
                   new_losses_per100=gr.new_losses_per100.mean(), recurrent_rate=gr.recurrent_rate.mean(), O=gr.O.sum(), E=gr.E.sum(),
                   logOE=mu, logOE_lo=lo, logOE_hi=hi, p=nb_p(w[r], nt, ntr))
        if r != 'retrain':
            x = (w[r] - w['retrain']).dropna(); m2, l2, h2 = nadeau_bengio(x, nt, ntr)
            row.update(vs_retrain=m2, vs_retrain_lo=l2, vs_retrain_hi=h2, p_vs_retrain=nb_p(x, nt, ntr))
        CS.append(row)
CS = pd.DataFrame(CS)
low_events = CS.detected_per_split < 10        # fewer than 10 reference-detected events per split
CS.loc[low_events, ['p', 'p_vs_retrain']] = np.nan           # too few events per split for inference: reported, not tested
CS = holm_by(CS, ['dataset', 'route'], 'p', 'p_holm'); CS = holm_by(CS, ['dataset', 'route'], 'p_vs_retrain', 'p_holm_vs_retrain')
CS['low_events'] = low_events; CS.to_csv(OUT / 'CLINICAL_subgroups_SUMMARY.csv', index=False)
for name, g in CS.groupby('dataset', sort=False):
    print(f'\n=== {name} · margin-adjusted enrichment of recurrent losses, exp(logOE) = observed / expected at equal margin (* = Holm < 0.05)')
    t = g.assign(cell=[('n/a' if pd.isna(a) else f'{np.exp(a):.2f} [{np.exp(l):.2f}, {np.exp(h):.2f}]') + (' *' if (ph < 0.05) else '') + (' (few detected events)' if le else '')
                       for a, l, h, ph, le in zip(g.logOE, g.logOE_lo, g.logOE_hi, g.p_holm.fillna(1), g.low_events)])
    display(t.pivot_table(index=['variable', 'level'], columns='route', values='cell', aggfunc='first'))
    ref = g[g.route == 'retrain'][['variable', 'level', 'events_per_split', 'ref_sensitivity']].round(3)
    print('events per split and reference sensitivity (existing errors, before any simplification):'); display(ref.reset_index(drop=True))
SIG = CS[(CS.route.isin(PRIMARY_ROUTES)) & (CS.p_holm_vs_retrain < 0.05) & (CS.vs_retrain > 0)]
print('\nSubgroups over-represented among recurrent losses BEYOND retraining (Holm < 0.05):'); display(SIG[['dataset', 'route', 'variable', 'level', 'vs_retrain', 'vs_retrain_lo', 'vs_retrain_hi']].round(3))

# ---------------- transfer to held-out regions
TRANSFER = pd.DataFrame()
if REGIONS and REGION_DS in ROWS:
    DR, _ = load_rows(OUT / 'regions', f'{REGION_DS}_region??', SIGNATURE); rr = []
    for var in SUBGROUPS[REGION_DS]:
        for r_, d in DR.groupby('region'):
            for x in char_unit(d, 'R', SUBGROUPS[REGION_DS], var): rr.append(dict(region=r_, **x))
    RR = pd.DataFrame(rr); rows = []
    for (var, L, route), g in RR.groupby(['variable', 'level', 'route']):
        base = CS[(CS.dataset == REGION_DS) & (CS.variable == var) & (CS.level == L) & (CS.route == route)]
        g = g[g.E >= 1]
        if base.empty or len(g) == 0: continue
        sgn = np.sign(base.logOE.iloc[0])
        rows.append(dict(variable=var, level=L, route=route, split_estimate=base.logOE.iloc[0], regions=len(g), same_sign=int((np.sign(g.logOE) == sgn).sum()),
                         region_mean=g.logOE.mean()))
    TRANSFER = pd.DataFrame(rows); TRANSFER.to_csv(OUT / 'CLINICAL_transfer_to_regions.csv', index=False)
    print(f'\nTRANSFER to held-out regions ({REGION_DS}): sign agreement of log(O/E) with the split estimate (regions with expected >= 1)')
    display(TRANSFER[TRANSFER.route.isin(PRIMARY_ROUTES + ['retrain'])].round(3))
""")

# =====================================================================================================================
md(r"""
## 8 · Performance, calibration, fiabilité et coûts — au même budget d'alertes

MCC, sensibilité, faux positifs pour 1 000 patients, nouveaux cas manqués et pertes nettes pour 100 événements (au-delà de 2 ré-entraînements), Brier, rapport observé/attendu et pente de calibration, taille sérialisée, latence CPU médiane (3 passages, ms pour 1 000 patients), nombre de mesures cliniques nécessaires. La régression logistique est **réglée** (C sur la validation) ; on regarde si son MCC élevé cache des pertes individuelles reproductibles (contre-exemple « mêmes performances, autres patients »).
""")

code(r"""
def mcc_of(y, a):
    tp = float((y & a).sum()); fp = float((~y & a).sum()); fn = float((y & ~a).sum()); tn = float((~y & ~a).sum())
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)); return (tp * tn - fp * fn) / den if den else 0.0

def calib(y, p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4); lg = np.log(p / (1 - p)).reshape(-1, 1)
    slope = float(LogisticRegression(C=1e6, max_iter=2000).fit(lg, y).coef_[0, 0]) if 0 < y.mean() < 1 else np.nan
    return float(np.mean((p - y) ** 2)), float(y.mean() / p.mean()), slope

PERF = []
cost_key = {'ref': 'ref', 'thin16|A': 'thin16', 'thin4|A': 'thin4', 'shallower|A': 'shallower', 'feat|A': 'feat', 'logistic|A': 'logistic', 're1': 'ref'}
for name, D in ROWS.items():
    nt, ntr = NTT[name]
    for b in BLOCKS:
        recs = {}
        for s, d in D.groupby('split'):
            y = (d.y == 1).to_numpy(); ref = (d[f'{b}|ref'] == 1).to_numpy(); tp = y & ref; ev = y.sum()
            floor = np.mean([(tp & (d[f'{b}|{r}'] != 1).to_numpy()).sum() for r in ('re1', 're2')])
            floor_net = np.mean([(tp & (d[f'{b}|{r}'] != 1).to_numpy()).sum() - (y & ~ref & (d[f'{b}|{r}'] == 1).to_numpy()).sum() for r in ('re1', 're2')])
            for arm in SCORED:
                a = (d[f'{b}|{arm}'] == 1).to_numpy(); r = recs.setdefault(arm, {k: [] for k in ['alert', 'mcc', 'dmcc', 'sens', 'fp1000', 'excess', 'net', 'brier', 'oe', 'slope']})
                br, oe, sl = calib(y.astype(int), d[f'{b}|score|{arm}'])
                for k, v in [('alert', a.mean()), ('mcc', mcc_of(y, a)), ('dmcc', mcc_of(y, a) - mcc_of(y, ref)), ('sens', (y & a).sum() / max(1, ev)), ('fp1000', 1000 * (~y & a).sum() / len(y)),
                             ('excess', 100 * ((tp & ~a).sum() - floor) / ev), ('net', 100 * (((tp & ~a).sum() - (y & ~ref & a).sum()) - floor_net) / ev), ('brier', br), ('oe', oe), ('slope', sl)]:
                    r[k].append(v)
        C0 = MARK[name][0][b]['costs']
        for arm, r in recs.items():
            ck = cost_key[arm]; is_ref = arm == 'ref'
            PERF.append(dict(dataset=name, block=b, route=arm.replace('|A', ''), clinical_variables=C0[ck]['clinical_variables'],
                             kilobytes=round(np.mean([m[b]['costs'][ck]['bytes'] for m in MARK[name]]) / 1000, 1),
                             ms_per_1000=round(np.median([m[b]['costs'][ck]['ms_per_1000_rows'] for m in MARK[name]]), 2),
                             alert_pct=round(100 * np.mean(r['alert']), 2), sensitivity=round(np.mean(r['sens']), 3), MCC=round(np.mean(r['mcc']), 4),
                             delta_MCC='reference' if is_ref else fmt(nadeau_bengio(r['dmcc'], nt, ntr), 4), FP_per1000=round(np.mean(r['fp1000']), 1),
                             excess_new_misses_per100='reference' if is_ref else fmt(nadeau_bengio(r['excess'], nt, ntr)),
                             net_lost_per100='reference' if is_ref else fmt(nadeau_bengio(r['net'], nt, ntr)),
                             brier=round(np.mean(r['brier']), 4), obs_over_exp=round(np.mean(r['oe']), 2), calib_slope=round(np.nanmean(r['slope']), 2)))
PERF = pd.DataFrame(PERF); PERF.to_csv(OUT / 'PERFORMANCE_calibration_costs.csv', index=False)
for (name, b), g in PERF.groupby(['dataset', 'block'], sort=False):
    print(f'\n=== {name} · {BLOCK_NAME[b]} · excess and net relative to 2 retrained copies'); display(g.drop(columns=['dataset', 'block']).reset_index(drop=True))
TIES = []
for name in MARK:
    for m in MARK[name]:
        for col, t in m['T']['ties'].items(): TIES.append(dict(dataset=name, column=col, val_alert=m['T']['alert_rate_val'][col], **t))
TIES = pd.DataFrame(TIES).groupby(['dataset', 'column']).mean(numeric_only=True).reset_index(); TIES.to_csv(OUT / 'CHECK_thresholds_and_ties.csv', index=False)
print('\nTHRESHOLD AUDIT: columns whose validation alert rate exceeds the budget by > 1 point because of ties at the threshold:')
display(TIES[TIES.val_alert > BUDGET + 0.01].round(4))
print('Logistic C chosen on validation:', {n: Counter(m['T']['logistic_C'] for m in MARK[n]).most_common(3) for n in MARK})
""")

# =====================================================================================================================
md(r"""
## 9 · Expériences secondaires : gradient boosting (limité) et validation externe (désactivée par défaut)

**Boosting.** Trois boostings indépendants (graines différentes, `max_features = 0.8` pour qu'un ré-entraînement varie) : la référence A, une version B, et un troisième pour le plancher de ré-entraînement. Voies : **troncature** aux 100, 50, 25, 12, 6, 3 premières itérations (ce n'est **pas** l'équivalent de la réduction d'arbres d'une forêt : les itérations ne sont pas interchangeables), profondeur 2, et ré-entraînement complet. Question limitée : la troncature d'un boosting perd-elle des patients comme du bruit (comme la forêt) ou de façon structurée ?

**Validation externe.** Ne s'exécute que si `EXTERNAL['enabled'] = True` **et** que les sept attestations sont vraies. Fichier attendu (CSV, jamais copié dans l'archive) : colonnes `source` (`development` ou `external`), `group_id`, `y` (0/1), puis les prédicteurs harmonisés, identiques dans les deux sources. Même cible, même horizon, même origine temporelle, même fenêtre de disponibilité des variables, définitions harmonisées, population indépendante. Deux tâches cliniques différentes ne sont jamais appelées « validation externe ». MIMIC-IV et eICU exigent un accès PhysioNet accrédité : ce notebook ne télécharge rien de restreint.
""")

code(r"""
# ---------------- boosting
BOOST = pd.DataFrame()
def hgb(seed, depth=None):
    return HistGradientBoostingClassifier(max_iter=BOOST_ITERS, learning_rate=0.05, max_leaf_nodes=31, max_depth=depth, l2_regularization=1.0,
                                          max_features=0.8, early_stopping=False, random_state=seed)
if RUN_BOOSTING:
    try:
        hgb(0).get_params()['max_features']
    except KeyError:
        print('Boosting block skipped: scikit-learn >= 1.4 is needed for max_features.'); RUN_BOOSTING = False
if RUN_BOOSTING:
    for name in [n for n in BOOST_DATASETS if n in DATA]:
        X, y, groups, meta = DATA[name]
        for s in range(min(BOOST_SPLITS, N_SPLITS)):
            rows_f, js = OUT / 'boost' / f'{name}_split{s:02d}_rows.csv.gz', OUT / 'boost' / f'{name}_split{s:02d}.json'
            if done(rows_f, js): print(f'boost {name} split {s:02d}: resumed'); continue
            t0 = time.time(); seed = SPLIT_SEED_BASE + 37 * s; tr, va, te = grouped_split(y, groups, seed)
            prep = make_preprocessor(X.iloc[tr]).fit(X.iloc[tr]); Xtr, Xva, Xte = [prep.transform(X.iloc[i]).astype(np.float32) for i in (tr, va, te)]
            df = pd.DataFrame({'split': s, 'row': te, 'y': y[te]})
            def rec(col, sv, st):
                thr = float(np.quantile(sv, 1 - BUDGET)); df[f'G|{col}'] = (np.asarray(st) >= thr).astype(np.int8); return thr
            for rep, sd in (('A', 11000), ('B', 12000)):
                m = hgb(seed + sd).fit(Xtr, y[tr])
                sva = list(m.staged_predict_proba(Xva)); ste = list(m.staged_predict_proba(Xte))
                thr = rec('ref' if rep == 'A' else 're2', sva[-1][:, 1], ste[-1][:, 1])
                if rep == 'A': df['G|margin'] = np.round(ste[-1][:, 1] - thr, 6)
                for it in BOOST_TRUNC: rec(f'trunc{it}|{rep}', sva[it - 1][:, 1], ste[it - 1][:, 1])
                sh = hgb(seed + sd + 500, depth=2).fit(Xtr, y[tr]); rec(f'depth2|{rep}', sh.predict_proba(Xva)[:, 1], sh.predict_proba(Xte)[:, 1])
                del m, sh
            m = hgb(seed + 13000).fit(Xtr, y[tr]); rec('re1', m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]); del m   # third booster: retraining floor = re1 vs re2
            save(rows_f, js, df, dict(signature=SIGNATURE, dataset=name, split=s, n_test=len(te), n_train=len(tr), seconds=round(time.time() - t0, 1)))
            print(f'boost {name} split {s:02d}: saved in {time.time() - t0:.0f} s', flush=True)
    rows = []
    for name in [n for n in BOOST_DATASETS if n in DATA]:
        DB, mkb = load_rows(OUT / 'boost', f'{name}_split??', SIGNATURE)
        if DB is None: continue
        nt, ntr = np.mean([m['n_test'] for m in mkb]), np.mean([m['n_train'] for m in mkb])
        units = {f'trunc{it}': (f'trunc{it}|A', f'trunc{it}|B') for it in BOOST_TRUNC}; units.update({'depth2': ('depth2|A', 'depth2|B'), 'retrain (two other full boosters)': ('re1', 're2')})
        per = {u: [pair_stats(d, 'G', a, b_) for _, d in DB.groupby('split')] for u, (a, b_) in units.items()}
        for u, L in per.items():
            rows.append(dict(dataset=name, unit=u, splits=len(L), loss_rate=np.mean([x['loss_rate'] for x in L]),
                             phi_margin5=fmt(nadeau_bengio([x['phiM5'] for x in L], nt, ntr)), logOR_continuous=fmt(nadeau_bengio([x['logor_cont'] for x in L], nt, ntr))))
    BOOST = pd.DataFrame(rows); BOOST.to_csv(OUT / 'BOOSTING_secondary.csv', index=False)
    print('GRADIENT BOOSTING (secondary, limited). Retraining floor = two further independently seeded full boosters.')
    display(BOOST.round(3))

# ---------------- optional external validation
EXT = pd.DataFrame()
if EXTERNAL['enabled']:
    miss = [k for k, v in EXTERNAL['attestation'].items() if v is not True]
    if miss: raise RuntimeError(f'External validation refused: attestations not confirmed {miss}. Nothing was run.')
    E = pd.read_csv(EXTERNAL['csv']); need = {'source', 'group_id', 'y'}
    if not need <= set(E.columns): raise RuntimeError(f'External file must contain {need}')
    if not set(E.source.unique()) == {'development', 'external'}: raise RuntimeError('source must contain exactly development and external')
    Xe = E.drop(columns=['source', 'group_id', 'y']); ye = E.y.astype(int).to_numpy(); ge = E.group_id.astype(str).to_numpy()
    dev, ext = np.where(E.source == 'development')[0], np.where(E.source == 'external')[0]
    assert set(ge[dev]).isdisjoint(set(ge[ext])), 'patients shared between development and external data'
    gss = GroupShuffleSplit(n_splits=1, test_size=0.1875, random_state=SPLIT_SEED_BASE + 999); a_, b_ = next(gss.split(dev, ye[dev], ge[dev]))
    c, i = train_block('E', Xe, ye, dev[a_], dev[b_], ext, SPLIT_SEED_BASE + 999, tuned=True, strict=False)
    de = pd.DataFrame({'split': 0, 'row': ext, 'y': ye[ext], **c}); u = unit_metrics(de, 'E', rates=i['alert_rate_val'])
    rng = np.random.default_rng(1); boots = []; gid = ge[ext]; ug = np.unique(gid); rows_of = {g_: np.where(gid == g_)[0] for g_ in ug}
    est = lambda uu: {**{r: h1_diff(uu[r], PRIMARY_METRIC) for r in PRIMARY_ROUTES}, **{f'{r}_vs_retrain': h2_diff(uu[r], PRIMARY_METRIC) for r in PRIMARY_ROUTES}}
    for _ in range(500):   # cluster bootstrap: resample patients (group_id), keep all their stays
        bi = np.concatenate([rows_of[g_] for g_ in rng.choice(ug, len(ug), replace=True)])
        boots.append(est(unit_metrics(de.iloc[bi].reset_index(drop=True), 'E', rates=i['alert_rate_val'])))
    B = pd.DataFrame(boots); E0 = est(u)
    EXT = pd.DataFrame([dict(contrast=c_, estimate=E0[c_], lo=B[c_].quantile(.025), hi=B[c_].quantile(.975), bootstrap='patient (group_id) cluster bootstrap, 500') for c_ in B.columns])
    EXT.to_csv(OUT / 'EXTERNAL_validation.csv', index=False); display(EXT.round(3))
else:
    print('External validation disabled (no authorised, harmonised external cohort supplied). No result is fabricated or substituted.')
""")

# =====================================================================================================================
md(r"""
## 10 · Décision GO / REVISE / STOP, figures, manifeste et archive

La règle de décision est celle de `PROTOCOL_LOCK.json`, appliquée mécaniquement. Elle n'est valable qu'en mode `FULL`.
""")

code(r"""
import matplotlib; import matplotlib.pyplot as plt
NAVY, TEAL, ORANGE, GREY, SLATE, RED = '#17324D', '#178F8A', '#D98C3F', '#AFC3CF', '#5E7486', '#B5473A'

# ---------------- decision
n_ds = len(ROWS); verdict_rows = []
for r in PRIMARY_ROUTES:
    h1 = PRIM[(PRIM.hypothesis == 'H1') & (PRIM.route == r)]; h2 = PRIM[(PRIM.hypothesis == 'H2') & (PRIM.route == r)]
    h3 = H3[(H3.route == r) & (H3.target == 'lost_by_A') & (H3.comparison == 'gain(route) - gain(retraining)')] if len(H3) else pd.DataFrame(columns=['supported'])
    rob = ROB[(ROB.route == r) & (ROB.hypothesis == 'H1') & ~((ROB.block == 'T') & (ROB.metric == PRIMARY_METRIC) & (ROB.matching == 'nearest'))]
    same_sign = float((np.sign(rob['diff']) == 1).mean()) if len(rob) else np.nan
    if len(REG): reg_ok = REG[(REG.route == r) & REG.contrast.str.startswith('H1')]; same_sign = np.nanmean([same_sign] + list((reg_ok['median'] > 0).astype(float)))
    clin = SIG[SIG.route == r].dataset.nunique() if len(SIG) else 0
    verdict_rows.append(dict(route=r, H1_supported=int(h1.supported.sum()), H1_infeasible=int((~h1.feasible).sum()), H2_supported=int(h2.supported.sum()),
                             H3_supported=int(h3.supported.sum()) if len(h3) else 0, robustness_same_sign=round(same_sign, 2), clinical_beyond_retraining_datasets=int(clin), datasets=n_ds))
V = pd.DataFrame(verdict_rows)
go = ((V.H1_supported >= 3) & ((V.H2_supported >= 2) | (V.H3_supported >= 2)) & (V.robustness_same_sign >= 0.75) & (V.clinical_beyond_retraining_datasets >= 2)).any()
stop = (V.H1_supported <= 1).all() or ((V.H2_supported == 0) & (V.H3_supported == 0)).all()
VERDICT = 'GO' if go else ('STOP' if stop else 'REVISE')
display(V)
print('\n' + '=' * 100)
if MODE != 'FULL': print(f'MODE = {MODE}: the rule below is printed for checking only. It is NOT a decision.')
print(f'MECHANICAL VERDICT for a standalone manuscript: {VERDICT}')
claims = {
    '1. Routes differ from tree thinning at equal loss rate and margin (H1)': V.H1_supported.max() >= 3,
    '2. Not explained by ordinary retraining (H2) or carries clinical structure retraining lacks (H3)': ((V.H2_supported >= 2) | (V.H3_supported >= 2)).any(),
    '3. Margin-adjusted subgroup excess beyond retraining in >= 2 datasets': (V.clinical_beyond_retraining_datasets >= 2).any(),
    '4. Robust to reference, conditioning, matching and regions (>= 75% same sign)': (V.robustness_same_sign >= 0.75).any(),
    '5. External population': 'not tested' if not EXTERNAL['enabled'] else 'see EXTERNAL_validation.csv'}
for k, v in claims.items(): print(f'  {k}: ' + (v if isinstance(v, str) else ('SUPPORTED' if v else 'NOT SUPPORTED')))
print('A significant phi contrast alone is not evidence of clinical importance. Same cohorts as L1/L2: new splits re-estimate, they do not replicate on an independent population.')

# ---------------- figures
names = list(ROWS); fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.5), squeeze=False)
for ax, name in zip(axes[0], names):
    g = PER[(PER.block == 'T') & (PER.dataset == name)]
    th = g[g.unit.str.startswith('thin')].groupby('unit').agg(x=('loss_rate', 'mean'), y=(ALLG_METRIC, 'mean')).sort_values('x')
    ax.plot(100 * th.x, th.y, '-o', color=GREY, ms=3, label='fewer trees (48 to 2)')
    for unit, c, mk, lab in [('shallower_same', NAVY, 'o', 'shallower, same depth'), ('shallower_indep', NAVY, 'D', 'shallower, re-tuned'),
                             ('feat_same', ORANGE, 'o', '4 variables, same set'), ('feat_indep', ORANGE, 'D', '4 variables, re-selected'), ('retrain', SLATE, 's', 'full retraining')]:
        gu = g[g.unit == unit]
        if len(gu): ax.errorbar(100 * gu.loss_rate.mean(), gu[ALLG_METRIC].mean(), yerr=gu[ALLG_METRIC].std(), fmt=mk, color=c, ms=6, capsize=2, label=lab, mfc=c if mk != 'o' else 'white')
    ax.axhline(0, color=GREY, lw=.8, ls='--'); ax.set_title(name, fontsize=9, color=NAVY, loc='left'); ax.set_xlabel('Detected positives lost (%)'); ax.grid(alpha=.25)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
axes[0][0].set_ylabel('Same patients lost by two versions\n(phi within margin groups)'); axes[0][-1].legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(1, 1))
fig.tight_layout(); fig.savefig(OUT / 'figures' / 'fig1_reproducibility_vs_loss_rate.png', dpi=300, facecolor='white', bbox_inches='tight'); plt.show(); plt.close(fig)

P = PRIM.copy(); P['lab'] = P.dataset + ' · ' + P.route
fig, axes = plt.subplots(1, 2, figsize=(10, 0.35 * len(P) / 2 + 1.6), sharey=True)
for ax, hyp, title in [(axes[0], 'H1', 'H1: route − thinning at equal loss'), (axes[1], 'H2', 'H2: route − full retraining')]:
    q = P[P.hypothesis == hyp].reset_index(drop=True)
    for i, r in q.iterrows():
        c = NAVY if r.supported else GREY; ax.errorbar(r['diff'], i, xerr=[[r['diff'] - r.lo], [r.hi - r['diff']]] if not pd.isna(r.lo) else None, fmt='o', color=c, capsize=2)
    ax.set_yticks(range(len(q))); ax.set_yticklabels(q.lab, fontsize=7); ax.axvline(0, color=RED, lw=.8, ls='--'); ax.set_title(title, fontsize=9, color=NAVY, loc='left')
    ax.set_xlim(-1.5, 1.5); ax.set_xlabel('Difference in phi within margin groups (CI clipped at ±1.5)'); ax.grid(alpha=.25, axis='x')
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'figures' / 'fig2_primary_contrasts.png', dpi=300, facecolor='white', bbox_inches='tight'); plt.show(); plt.close(fig)

# ---------------- manifest and archive (no per-patient rows, no external data)
manifest = dict(status='complete' if all(len(MARK.get(n, [])) == N_SPLITS for n in DATA) else 'partial: ' + str({n: len(MARK.get(n, [])) for n in DATA}),
                mode=MODE, verdict=VERDICT if MODE == 'FULL' else f'not a decision ({MODE})', completed_utc=datetime.now(timezone.utc).isoformat(), config=CONFIG,
                signature=SIGNATURE, python=sys.version.split()[0], sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(),
                datasets_skipped=SKIPPED, data={n: DATA[n][3] for n in DATA}, regions=len(REGIONS), stage_A_sources=globals().get('A_SRC', {}),
                limits=['L1/L2 generated the hypotheses on the same four cohorts; L3 uses new splits and a locked protocol: a strengthened re-analysis, NOT a validation on independent external populations',
                        'Stage A cannot apply the validation alert-rate rule to L2 (validation alert rates were not saved in L2)',
                        'Repeated-split inference uses the Nadeau-Bengio correction, which is approximate; regions use the region as the unit, but training populations overlap',
                        'phi depends on the marginal loss rates; H2 compares routes with retraining at different loss rates (log odds ratios reported as a check)',
                        'Subgroups are prespecified but few; low-event subgroups are reported without tests',
                        'Gradient-boosting truncation is not equivalent to random-forest thinning; that block is secondary and limited',
                        'No external cohort unless EXTERNAL is enabled with all attestations'])
(OUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, default=str))
share = PROJECT_HOME / 'results' / (RUN_NAME + '_SHAREABLE.zip')
with zipfile.ZipFile(share, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.glob('*.csv')) + sorted(OUT.glob('*.json')) + sorted((OUT / 'audit_L2').glob('*.csv')):
        zf.write(p, arcname=p.relative_to(OUT).as_posix())
    for p in sorted((OUT / 'figures').glob('*.png')): zf.write(p, arcname='figures/' + p.name)
print('Saved ->', OUT); print('Shareable archive (aggregates only: no per-patient rows, no external data) ->', share)
""")

nb = dict(cells=[dict(cell_type=t, metadata={}, source=s.splitlines(keepends=True),
                      **(dict(execution_count=None, outputs=[]) if t == 'code' else {})) for t, s in cells],
          metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                        language_info=dict(name='python'), colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)
OUTFILE.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
OUTFILE.with_suffix('.py').write_text('\n\n'.join(s for t, s in cells if t == 'code') + '\n')
print('written', OUTFILE, len(cells), 'cells')
