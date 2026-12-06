"""Write the R325 diagnostic tables (Supplement) from results/325 CSVs.

Outputs (papers/submission_325/common/data/): size_by_class_split.tex, size_probe.tex
Usage: python scripts/revision325/diagnostic_tables.py
"""
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RES = PROJECT / 'results/325'
DATA = PROJECT / 'papers/submission_325/common/data'
COH = {'original': 'Archived', 'horizon7': 'Seven-day'}
SPLIT = {'train': 'Train', 'validation': 'Validation', 'test': 'Test'}


def iqr(r, col):
    return f"{r[col + '_median']:,.0f} [{r[col + '_q1']:,.0f}, {r[col + '_q3']:,.0f}]"


def size_table():
    d = pd.read_csv(RES / 'size_by_class_split.csv')
    rows = []
    for (c, s), g in d.groupby(['cohort', 'split'], sort=False):
        for _, r in g.iterrows():
            first = r.cls == 'positive'
            rows.append(' & '.join([COH[c] + ' ' + SPLIT[s] if first else '', 'Positive' if first else 'Other', f'{r.n:,}',
                                    iqr(r, 'retained_nodes'), iqr(r, 'full_history_nodes'), f'{100 * r.cap_reached:.1f}',
                                    f'{r.retained_nodes_auc_positive_larger:.3f}' if first else '',
                                    f'{r.full_history_nodes_auc_positive_larger:.3f}' if first else '']) + r'\\')
    body = '\n'.join(rows)
    (DATA / 'size_by_class_split.tex').write_text(r'''\begin{table}[H]\centering\small
\caption{Graph size by cohort, split and class: median [interquartile range] of retained and full-history node counts at the cutoff, and the share of graphs whose retained topology reaches the 128-edge cap. The last two columns give the ROC-AUC of the raw count used as a score for the positive class (no fitting); values above 0.5 mean that positives are larger.}\label{tab:size-split}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{llrrrrrr}\toprule
Cohort and split & Class & $n$ & Retained nodes & Full-history nodes & Cap (\%) & AUC retained & AUC full history\\\midrule
''' + body + r'''
\bottomrule\end{tabular}\end{adjustbox}\end{table}
''')


def probe_table():
    s = pd.read_csv(RES / 'probe_size.csv')
    lab = pd.read_csv(RES / 'probe_label.csv')
    rows = []
    for c in ('original', 'horizon7'):
        sz = s[(s.cohort == c) & (s.target == 'log1p_retained_nodes')]
        lb = lab[lab.cohort == c]
        m = lambda df, k: f'{df[k].median():.3f} [{df[k].min():.3f}, {df[k].max():.3f}]'
        rows.append(f"{COH[c]} & Size $R^2$ (probe) & {m(sz, 'r2_train')} & {m(sz, 'r2_validation')} & {m(sz, 'r2_test')}\\\\")
        rows.append(f" & Label ROC-AUC (probe) & {m(lb, 'probe_roc_train')} & {m(lb, 'probe_roc_validation')} & {m(lb, 'probe_roc_test')}\\\\")
        rows.append(f" & Label ROC-AUC (GIN head) & {m(lb, 'head_roc_train')} & {m(lb, 'head_roc_validation')} & {m(lb, 'head_roc_test')}\\\\")
    (DATA / 'size_probe.tex').write_text(r'''\begin{table}[H]\centering\small
\caption{Post hoc probes of the frozen mean--max GIN checkpoints (archived: GIN with weighted BCE; seven-day: GIN-0), median [min, max] over five seeds. Size $R^2$: ridge regression of $\log(1+|V|)$ on the pooled embedding, fitted on training contracts. Label ROC-AUC (probe): logistic regression on the same embedding, fitted on training labels. GIN head: the model's own scores. No model is retrained.}\label{tab:size-probe}
\begin{adjustbox}{max width=\linewidth}\begin{tabular}{llrrr}\toprule
Cohort & Quantity & Train & Validation & Test\\\midrule
''' + '\n'.join(rows) + r'''
\bottomrule\end{tabular}\end{adjustbox}\end{table}
''')


if __name__ == '__main__':
    size_table()
    probe_table()
    print('tables written')
