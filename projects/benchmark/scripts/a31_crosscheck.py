"""A31-05 completion check: the numbers of the new tables in the built manuscript agree with their sources.

* tab:dlg_scorecard (D-T1): pi_test, DLG-Base and DLG-Aug AP of every graph against the frozen primary table
  (tab:pr_auc_main of the same PDF source, itself checked against A28 by a29_pdf_qa) and the A29 real-label summary.
* tab:ladder (D-T2): mean delta AP, +/~/- counts and P(~) against results/a31/ablation/ladder_statistics.json.
Writes publication/<REV>/<REV>_TABLE_CROSSCHECK.json and exits non-zero on any mismatch.
  python a31_crosscheck.py
"""
from __future__ import annotations

import csv
import json
import re
import sys

from a29_common import PAPER_OUT, PUB_OUT, REV, ROOT, dump

RES31 = ROOT / 'projects/benchmark/results/a31'


def block(tex, label):
    i = tex.index('\\label{' + label + '}')
    return tex[i:tex.index('\\end{table}', i)]


def cells(line):
    return [c.strip() for c in line.replace('\\\\', '').split('&')]


def num(c):
    return float(re.sub(r'[^0-9.+\-]', '', c.replace('$', '')))


def main():
    tex = (PAPER_OUT / 'applsci' / f'DLG-Benchmark_{REV.upper()}_AppliedSciences.tex').read_text()
    errors, checked = [], 0
    # frozen primary table in the same source
    prim = {}
    for line in block(tex, 'tab:pr_auc_main').splitlines():
        if '&' in line and 'Dataset' not in line:
            c = cells(line.replace('\\midrule', '').replace('\\bottomrule', ''))
            name = re.sub(r'\$\^\\dagger\$', '', c[0]).strip()
            vals = [None if 'N/A' in x else num(re.sub(r'\\textbf\{([^}]*)\}', r'\1', x)) for x in c[1:9]]
            prim[name] = {'pi': vals[0], 'DLG-Base': vals[6], 'DLG-Aug': vals[7]}
    real = {}
    for r in csv.DictReader(open(ROOT / 'projects/benchmark/results/a29/real_label/real_label_summary.csv')):
        if r['model'] in ('DLG-Base', 'DLG-Aug'):
            real.setdefault(r['graph'], {})[r['model']] = float(r['pr_auc_mean'])
            real[r['graph']]['pi'] = float(r['test_prevalence_mean'])
    for line in block(tex, 'tab:dlg_scorecard').splitlines():
        if '&' not in line or 'Graph' in line or 'multicolumn' in line:
            continue
        c = cells(line)
        g, pi, base, aug = c[0], num(c[1]), num(c[2]), num(c[3])
        src = prim.get(g) or real.get(g)
        if src is None:
            errors.append(f'scorecard: no source for {g}')
            continue
        for k, v in (('pi', pi), ('DLG-Base', base), ('DLG-Aug', aug)):
            checked += 1
            if abs(round(src[k], 3) - v) > 5e-4 + 1e-12:
                errors.append(f'scorecard {g} {k}: table {v} vs source {src[k]}')
    st = json.loads((RES31 / 'ablation/ladder_statistics.json').read_text())['views']['main_18']
    keys = ['P1_depth', 'P2_structure_gcn', 'P3_fixed_fusion', 'P4_learned_alpha', 'P5_dlg_aug_design',
            'R1_dlg_base_vs_dominant', 'R2_dlg_aug_vs_dominant', 'S1_junction_relu']
    rows = [cells(l) for l in block(tex, 'tab:ladder').splitlines() if '&' in l and 'Contrast' not in l]
    if len(rows) != len(keys):
        errors.append(f'ladder: {len(rows)} rows, expected {len(keys)}')
    for key, c in zip(keys, rows):
        s = next(v[key] for v in st.values() if key in v)
        exp = [round(s['mean_delta_ap'], 4), f"{s['n_positive']}/{s['n_within_rope']}/{s['n_negative']}",
               round(s['P(practically equivalent)'], 2)]
        got = [num(c[2]), c[3], num(c[5])]
        checked += 3
        if abs(got[0] - exp[0]) > 5e-5 or got[1] != exp[1] or abs(got[2] - exp[2]) > 5e-3:
            errors.append(f'ladder {key}: table {got} vs source {exp}')
    out = {'release': REV, 'values_checked': checked, 'mismatches': errors, 'ok': not errors}
    dump(PUB_OUT / f'{REV.upper()}_TABLE_CROSSCHECK.json', out)
    print(json.dumps(out, indent=1))
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
