"""R325 manuscript QA: checks the R325 work-order criteria (and the R324 checks that still apply).

Usage: python scripts/revision325/qa.py   (after build.py and build_korean.py). Writes reports/325/qa.json; exits 1 on failure.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
PAPER = PROJECT / 'papers/submission_325'
COMMON = PAPER / 'common'
OLD = PROJECT / 'papers/submission_324/common'
RESULTS = PROJECT / 'results'
OUTPUT = PROJECT / 'submission'
TITLE = 'Observation Time and Graph Size: Two Simple Requirements for Evaluating Graph Neural Networks in Blockchain Anomaly Detection'
checks = {}


def check(name, ok, detail=''):
    checks[name] = {'pass': bool(ok), 'detail': detail}


def strip_comments(text):
    return '\n'.join(re.sub(r'(?<!\\)%.*', '', line) for line in text.splitlines())


def words(text):
    text = re.sub(r'\\(input|label|ref|cite|STab|includegraphics)\{[^}]*\}', ' ', text)
    text = re.sub(r'\\begin\{(table|figure|equation)\}.*?\\end\{\1\}', ' ', text, flags=re.S)
    return len(re.sub(r'\\[a-zA-Z]+|[{}$]', ' ', text).split())


def section(text, start_label, end_pattern):
    i = text.index(start_label)
    m = re.compile(end_pattern).search(text, i + len(start_label))
    return text[i:m.start() if m else len(text)]


sources = {p.relative_to(COMMON).as_posix(): strip_comments(p.read_text()) for p in COMMON.rglob('*.tex') if p.name != 'supplement_refs.tex'}
venues = {p.parent.name: strip_comments(p.read_text()) for p in (PAPER / 'venues').glob('*/*.tex')}
body = sources['manuscript_body.tex']
abstract = (COMMON / 'abstract.txt').read_text().strip()
alltext = '\n'.join(list(sources.values()) + list(venues.values()))

# --- Title (P0-1): five places agree.
cover = (OUTPUT / 'applsci/325/cover_letter.md').read_text() if (OUTPUT / 'applsci/325/cover_letter.md').exists() else ''
ko_tex = PAPER / 'build/korean/tds_325_korean.tex'
places = {'preprint \\title': '\\title{' + TITLE + '}' in venues['preprints'],
          'applsci \\Title': '\\Title{' + TITLE + '}' in venues['applsci'],
          'supplement': TITLE in sources['supplement/supplement.tex'],
          'cover letter': TITLE in cover,
          'Korean edition': ko_tex.exists() and TITLE in ko_tex.read_text()}
check('P0-1 title identical in 5 places', all(places.values()), places)
check('P0-1 title names anomaly detection (option A confirmed by the authors 2026-12-06)', 'Anomaly Detection' in TITLE)
check('P0-1 old title removed', 'Auditing Sampling-Associated' not in alltext + cover)

# --- Abstract (P0-2).
nums = re.findall(r'\d+(?:[.,]\d+)*', abstract)
check('P0-2 abstract <= 220 words', len(abstract.split()) <= 220, len(abstract.split()))
check('P0-2 abstract <= 7 numbers', len(nums) <= 7, nums)
check('P0-2 abstract states both conditions', 'First, the observation time must be fixed' in abstract and 'Second, graph size must be controlled' in abstract)
check('P0-2 abstract identical in venues', all(abstract in v for v in venues.values()))
check('P0-2 "audit" not in abstract body', 'audit' not in abstract.lower())

# --- Introduction leads with both findings (P0-3).
intro = body[:body.index('\\section{Related Work}')]
first = intro.split('\n\n')[0]
check('P0-3 first paragraph states both findings', 'observ' in first.lower() and 'graph size' in first.lower() and '2.93' in first and '56.99' in first)
check('P0-3 RQs and contributions 1:1', intro.count('\\textbf{RQ') == 3 and intro.count('\\textbf{(RQ') == 3 and 'fig:size-gin' in intro)

# --- Methods H1/H2 designs with predictions (P0-4) and Results 1:1 (P0-6).
d1 = section(body, '\\label{sec:design-time}', r'\\subsection\{')
d2 = section(body, '\\label{sec:design-size}', r'\\subsection\{')
check('P0-4 Design 1 ends with prediction -> Section 4.1', 'Prediction (tested in Section~\\ref{sec:res-time})' in d1)
check('P0-4 Design 2 rationale has literature, data, structure', all(k in d2 for k in ('(i) Literature', '(ii) Data', '(iii) Structure', 'xu2019gin')))
check('P0-4 Design 2 ends with predictions 2a-2c -> Sections 4.2-4.4', all(k in d2 for k in ('(2a)', '(2b)', '(2c)', 'sec:res-size7', 'sec:res-lifetime')))
check('P0-4 size paragraphs removed from diagnostics', 'Size readouts' not in body and 'Count-only controls.}' not in body and 'Additional Diagnostics' not in body)
openers = {'sec:res-time': 'H1 predicted', 'sec:res-size7': 'Prediction 2b expected', 'sec:res-size-arch': 'Prediction 2a expected',
           'sec:res-lifetime': 'Prediction 2c expected'}
ok = {}
for lab, opener in openers.items():
    part = body[body.index('\\label{' + lab + '}'):]
    ok[lab] = part.split('\n', 1)[1].lstrip().startswith(opener)
check('P0-6 Results sections open with the prediction they test', all(ok.values()), ok)
order = [body.index('\\label{' + k + '}') for k in ('sec:res-time', 'sec:res-size7', 'sec:res-size-arch', 'sec:res-lifetime', 'sec:robustness')]
check('P0-6 Results order H1 -> H2 (7-day, archived, lifetime) -> robustness', order == sorted(order))
check('P0-6 small archived gain stated as post hoc', 'was not predicted, so we examined it post hoc' in body)

# --- Figure 2 and paired Results figure (P0-5).
check('P0-5 Figure 2 and paired results figure', 'figures/fig_size_gin.pdf' in body and 'figures/readout_size.pdf' in body
      and (COMMON / 'figures/fig_size_gin.pdf').exists() and (COMMON / 'figures/readout_size.pdf').exists())

# --- Side material moved to the Supplement (P0-7).
check('P0-7 time ablation equation only in Supplement', '\\phi_j(u_i)' not in body and '\\phi_j(u_i)' in sources['supplement/supplement.tex'])
check('P0-7 recurrent comparator details only in Supplement', 'gated recurrent unit' not in body and 'gated recurrent unit' in sources['supplement/supplement.tex'])
check('P0-7 MC-dropout family not in body', 'MC dropout' not in body and 'deep ensemble' not in body)

# --- Size share of Methods + Results (target about 40%).
r_time = section(body, '\\label{sec:res-time}', r'\\subsection\{')
r_size = sum(words(section(body, '\\label{' + k + '}', r'\\subsection\{')) for k in ('sec:res-size7', 'sec:res-size-arch', 'sec:res-lifetime'))
share = (words(d2) + r_size) / (words(d1) + words(d2) + words(r_time) + r_size)
# Author decision 2026-12-06: the current balance (about 50:50) is accepted; the check only guards against either design vanishing.
check('Size share of the two designs and their results 30-60%', 0.30 <= share <= 0.60, round(share, 3))

# --- Discussion and Conclusions (P0-8).
disc = section(body, '\\section{Discussion}', r'\\section\{Limitations\}')
check('P0-8 Discussion has the window-size interaction paragraph', 'The observation window decides what size means' in disc)
concl = section(body, '\\section{Conclusions}', r'\\supplementary')
check('P0-8 Conclusions open with the two conditions', concl.split('\n', 2)[2].startswith('Two simple conditions'))

# --- R324 checks that still apply.
for word in ('pending', 'approval', 'subject to review'):
    hits = [k for k, v in {**sources, **venues}.items() if word in v.lower()]
    check(f'R324 no "{word}"', not hits, hits)
allowed = re.compile(r'\\path\{(original|horizon7)\}|original draft')
residue = [k for k, v in sources.items() for m in re.finditer(r'original|Original|horizon7|full-archive|Cohort A|Cohort B', v)
           if not allowed.search(v[max(0, m.start() - 7):m.end() + 7])]
check('R324 cohort names', not residue, residue)
check('R324 no zero SD', '$\\pm$ 0.0000' not in alltext)
check('R324 DOI and licences via macros', '\\TDSDataDOI' in sources['replay_reference.tex'] and '\\TDSScoreLicense' in sources['declarations.tex'])

# --- Numbers: no number of the R324 article is changed. Every number in the R325 body must appear in the R324 body,
# the R324/R325 tables, or the R325 diagnostics (results/325); new diagnostic numbers are checked against the CSVs.
def numset(text):
    text = re.sub(r'\\(label|ref|cite|STab|path|url|texttt|input|includegraphics)\{[^}]*\}', ' ', text)
    text = re.sub(r'\[width=[^\]]*\]', ' ', text)
    return set(re.findall(r'\d+(?:[.,]\d+)*', text))
old_text = '\n'.join(p.read_text() for p in OLD.rglob('*.tex'))
new_tables = '\n'.join(sources[k] for k in sources if k.startswith('data/'))
diag = json.dumps(json.loads((RESULTS / '325/p1_1_summary.json').read_text()))
# Derived values: archived GIN-size gain 0.4793-0.4524 = +0.027, GIN-sum 0.4438-0.4524 = -0.009; 1.5 = boxplot whisker rule.
known = numset(old_text) | numset(new_tables) | numset(diag) | {'2a', '2b', '2c', '0.027', '0.009', '1.5'}
extra = sorted(numset(body) - known)
check('Numbers: body introduces no number outside R324 + diagnostics', not extra, extra)
probe = pd.read_csv(RESULTS / '325/probe_size.csv')
lab = pd.read_csv(RESULTS / '325/probe_label.csv')
sz = pd.read_csv(RESULTS / '325/size_by_class_split.csv').set_index(['cohort', 'split', 'cls'])
med = lambda c, col: probe[(probe.cohort == c) & (probe.target == 'log1p_retained_nodes')][col].median()
expect = {'7-day size R2 train': f"{med('horizon7', 'r2_train'):.3f}", '7-day size R2 test': f"{med('horizon7', 'r2_test'):.3f}",
          'archived size R2 test': f"{med('original', 'r2_test'):.3f}",
          '7-day probe ROC test': f"{lab[lab.cohort == 'horizon7'].probe_roc_test.median():.3f}",
          '7-day head ROC test': f"{lab[lab.cohort == 'horizon7'].head_roc_test.median():.3f}",
          'archived test full-history medians': f"{sz.loc[('original', 'test', 'positive'), 'full_history_nodes_median']:.0f} versus {sz.loc[('original', 'test', 'other'), 'full_history_nodes_median']:,.0f}",
          '7-day test full-history medians': f"{sz.loc[('horizon7', 'test', 'positive'), 'full_history_nodes_median']:.0f} versus {sz.loc[('horizon7', 'test', 'other'), 'full_history_nodes_median']:.0f}",
          'archived train full-history AUC': f"{sz.loc[('original', 'train', 'positive'), 'full_history_nodes_auc_positive_larger']:.3f}"}
missing = {k: v for k, v in expect.items() if v.replace('-', '$-$') not in body and v not in body}
check('P1-1 diagnostic numbers match results/325', not missing, missing or f'{len(expect)} values')
summary = json.loads((RESULTS / '325/p1_1_summary.json').read_text())
check('P1-1 direction sentence allowed by frozen rule', summary['D1']['rule_direction_reversal_satisfied'])
check('P1-1 protocol frozen before outputs', (RESULTS / '325/protocol_freeze_325.json').exists() and (RESULTS / '325/protocol_amendment_325a.json').exists())

# --- Supplement numbering vs the contents line.
receipt = json.loads((PROJECT / 'reports/325/build_receipt.json').read_text())
labels = receipt['supplement_labels']
expected = ['tab:fullmetrics', 'tab:horizon', 'tab:archival', 'tab:statistics', 'tab:chain', 'tab:operating', 'tab:matched-prevalence',
            'tab:tree-grid', 'tab:checklist', 'tab:counterparty', 'tab:neural-grid', 'tab:windows', 'tab:long-refits', 'tab:direction',
            'tab:size-split', 'tab:size-probe', 'tab:seeds', 'tab:environment']
check('Supplement contents numbering', labels == {k: f'S{i}' for i, k in enumerate(expected, 1)}, labels)
check('All \\STab labels defined', set(re.findall(r'\\STab\{([^}]+)\}', body)) <= set(labels))

# --- Pages and editions.
pages = {}
for venue, name in (('applsci', 'tds_325_applsci.pdf'), ('preprints', 'tds_325_preprints.pdf')):
    out = subprocess.run(['pdfinfo', str(OUTPUT / venue / '325' / name)], capture_output=True, text=True).stdout
    pages[venue] = int(re.search(r'Pages:\s+(\d+)', out).group(1))
# Author decision 2026-12-06: MDPI has no length limit; about 30 pages is acceptable (overflow goes to the Supplement).
check('Pages: applsci article <= 30 (author decision 2026-12-06)', pages['applsci'] <= 30, pages)
ko = PAPER / 'korean/tds_325_korean.pdf'
check('Korean edition built', ko.exists())

failed = [k for k, v in checks.items() if not v['pass']]
(PROJECT / 'reports/325').mkdir(parents=True, exist_ok=True)
(PROJECT / 'reports/325/qa.json').write_text(json.dumps({'failed': failed, 'checks': checks}, indent=2, default=str) + '\n')
for k, v in checks.items():
    print(('PASS ' if v['pass'] else 'FAIL ') + k, '' if v['pass'] and not isinstance(v['detail'], (list, dict)) else v['detail'])
sys.exit(1 if failed else 0)
