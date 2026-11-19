# ===== Q1 figures (standalone cell: reads the CSV tables, no recomputation) =====
import os, pandas as pd
from pathlib import Path
try:
    from google.colab import drive; drive.mount('/content/drive')
except ImportError: pass
OUT = Path('/content/drive/MyDrive/CHICCO_MEGA_RESEARCH/results/MANUSCRIPT_OUTPUTS_20261118'); FIG = OUT / 'figures_q1'; FIG.mkdir(exist_ok=True)
try:
    import plotnine
except ImportError:
    import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'plotnine'])
from plotnine import (ggplot, aes, geom_point, geom_errorbar, geom_hline, geom_col, geom_text, facet_wrap, labs, theme_bw, theme,
                      element_text, element_blank, element_rect, position_dodge, scale_y_continuous, scale_color_manual, scale_fill_manual, coord_flip)

DS = {'diabetes_130': 'Diabetes 130', 'support2': 'SUPPORT2', 'physionet_2012': 'PhysioNet 2012', 'gusto': 'GUSTO-I'}
RN = {'thin16': 'Fewer trees (16)', 'retrain': 'Full forest, retrained', 'shallower': 'Shallower trees', 'feat4': 'Four clinical variables', 'logistic': 'Logistic regression'}
# one colour per model in every figure (Okabe-Ito, colour-blind safe); greys = forests with all inputs and full depth
COL = {'Full forest (reference)': '#000000', 'Full forest, retrained': '#666666', 'Fewer trees (16)': '#A6A6A6', 'Fewer trees (4)': '#CFCFCF',
       'Shallower trees': '#0072B2', 'Four clinical variables': '#E69F00', 'Logistic regression': '#CC79A7'}
lab3 = lambda v: [f'{x:.3f}' for x in v]
base = theme_bw(base_size=10) + theme(panel_grid_minor=element_blank(), strip_background=element_rect(fill='#EFEFEF', color='#BFBFBF'),
                                      strip_text=element_text(size=9, weight='bold'), axis_text=element_text(size=8.5), legend_position='bottom',
                                      legend_title=element_blank(), legend_text=element_text(size=8.5))
def save(p, name, w, h):
    try:
        p.save(FIG / f'{name}.pdf', width=w, height=h, units='in', verbose=False); p.save(FIG / f'{name}.png', width=w, height=h, units='in', dpi=200, verbose=False); print('saved', name)
    except Exception as e: print('NOT SAVED', name, type(e).__name__, e)

# Fig 1 — recurrence across trainings (horizontal, no rotated labels)
I = pd.read_csv(OUT / 'TABLE_5_icc_recurrence_exploratory.csv')
I['model'] = pd.Categorical(I.route.map(RN), list(RN.values())[::-1]); I['dataset_name'] = pd.Categorical(I.dataset.map(DS), list(DS.values()))
save(ggplot(I, aes('model', 'icc', color='model')) + geom_hline(yintercept=0, linetype='dashed', color='#8C8C8C')
     + geom_errorbar(aes(ymin='icc_lo', ymax='icc_hi'), width=0.3, size=0.7) + geom_point(size=2.6) + coord_flip()
     + facet_wrap('~dataset_name', nrow=1) + scale_color_manual(values=COL, guide=None) + scale_y_continuous(labels=lab3, breaks=[0, 0.25, 0.5])
     + labs(x='', y='Recurrence of lost detections across trainings (ICC beyond the decision margin)') + base, 'fig1_icc_recurrence', 7.2, 2.6)

# Fig 2 — H1 with two references
T2 = pd.read_csv(OUT / 'TABLE_2_H1_H2_contrasts.csv'); T2 = T2[T2.hypothesis == 'H1'].copy()
T2['reference'] = T2.reference.map({'original (prespecified)': 'Original reference (prespecified)', 'independent forest re2 (post hoc)': 'Independent reference forest (post hoc)'})
T2['reference'] = pd.Categorical(T2.reference, ['Original reference (prespecified)', 'Independent reference forest (post hoc)'])
T2['dataset_name'] = pd.Categorical(T2.dataset.map(DS), list(DS.values())[::-1])
save(ggplot(T2, aes('dataset_name', 'diff', color='reference')) + geom_hline(yintercept=0, linetype='dashed', color='#8C8C8C')
     + geom_errorbar(aes(ymin='lo', ymax='hi'), width=0.25, size=0.7, position=position_dodge(width=0.55)) + geom_point(size=2.4, position=position_dodge(width=0.55))
     + coord_flip() + facet_wrap('~route', nrow=1) + scale_color_manual(values={'Original reference (prespecified)': '#0072B2', 'Independent reference forest (post hoc)': '#D55E00'})
     + scale_y_continuous(labels=lab3) + labs(x='', y='Difference in φ within margin groups (route − fewer trees)') + base, 'fig2_H1_reference_sensitivity', 7.2, 3.2)

# Fig 3 — H3
T3 = pd.read_csv(OUT / 'TABLE_3_H3_predictability.csv'); T3 = T3[T3.target == 'lost_by_A'].copy()
T3['route'] = pd.Categorical(T3.route, ['Shallower trees', 'Four clinical variables', 'Logistic regression'])
T3['dataset_name'] = pd.Categorical(T3.dataset.map(DS), list(DS.values())[::-1])
save(ggplot(T3, aes('dataset_name', 'diff', color='route')) + geom_hline(yintercept=0, linetype='dashed', color='#8C8C8C')
     + geom_errorbar(aes(ymin='lo', ymax='hi'), width=0.25, size=0.7, position=position_dodge(width=0.6)) + geom_point(size=2.4, position=position_dodge(width=0.6))
     + coord_flip() + scale_color_manual(values=COL) + scale_y_continuous(labels=lab3)
     + labs(x='', y='AUROC gain in predicting lost detections (route − retraining)') + base, 'fig3_H3_predictability', 6.0, 3.4)

# Fig 4 — MCC, side-by-side bars with values
T1 = pd.read_csv(OUT / 'TABLE_1_performance_10_metrics_and_costs.csv')
order = ['Full forest (reference)', 'Full forest, retrained', 'Fewer trees (16)', 'Fewer trees (4)', 'Shallower trees', 'Four clinical variables', 'Logistic regression']
T1['model'] = pd.Categorical(T1.model, order[::-1]); T1['dataset_name'] = pd.Categorical(T1.dataset.map(DS), list(DS.values())); T1['lab'] = T1.MCC.map(lambda v: f'{v:.3f}')
save(ggplot(T1, aes('model', 'MCC', fill='model')) + geom_col(width=0.75) + geom_text(aes(label='lab'), ha='left', nudge_y=0.008, size=7)
     + coord_flip() + facet_wrap('~dataset_name', nrow=1) + scale_fill_manual(values=COL, guide=None)
     + scale_y_continuous(labels=lab3, limits=(0, 0.56), breaks=[0, 0.2, 0.4]) + labs(x='', y='MCC at a 10% alert budget (mean over 30 splits)') + base, 'fig4_MCC_by_model', 7.2, 2.8)
print('Figures in', FIG)
