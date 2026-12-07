"""Numbers, generated tables, figures and text for the A31 manuscript (DLG-GNN validation paper).

Builds on a29_numbers.build_all() (frozen primary tables and A29 extension results, unchanged) and adds
the A31 items: the DLG scorecard (D-T1, D-F1), the D3 ladder ablation (D-T2, D-F2), the DOMINANT/DLG
difference table (D-T3) and the A31 abstract, key findings and keywords. Every number printed here is
read from results/a29, results/a31 or the frozen A28 tables. Consumed by a29_build_manuscript.py when REV >= 'a31'.
"""
from __future__ import annotations

import csv
import json
import re

import numpy as np

import a29_numbers as base
from a29_common import EVIDENCE_TAG, LOCAL, REV, ROOT, read_json
from a29_numbers import NUMWORD, f4, oxford, pending, table

RES31 = ROOT / 'projects/benchmark/results/a31'
TPL31 = ROOT / 'projects/benchmark/papers/a31/template'
FIG31 = LOCAL.parent / 'a31' / 'figures'
PENDING = base.PENDING

KEYWORDS = ('graph anomaly detection; DLG-GNN; unsupervised learning; graph autoencoder; fraud detection; cybersecurity; '
            'GPU memory; ablation study; reproducibility')
FEATURED = ('Tells fraud and security teams when the unsupervised DLG-GNN is worth using: it fits full-size graphs in GPU memory '
            'with an exact loss, but its local--global components add no detection quality over a depth-matched graph autoencoder, '
            'so the target graph, a feature-only baseline and a small labelled sample should decide.')

GROUPS = [('Blockchain (DLG\'s original domain)', ['Ethereum', 'BSC', 'Polygon']),
          ('Other finance', ['Elliptic', 'DGraphFin', 'BitcoinOTC']),
          ('Cybersecurity (external)', ['LANL-RedTeam']),
          ('Injected anomalies', ['Yelp-Syn', 'Amazon-Syn', 'Reddit-Syn', 'Flickr-Syn', 'Cora-Syn', 'CiteSeer-Syn', 'PubMed-Syn']),
          ('Real labels, own edges', ['Weibo', 'Reddit-Real', 'Tolokers', 'Amazon-Fraud', 'YelpChi'])]
SHORT = {'AnomalyDAE': 'AnomalyDAE', 'DOMINANT': 'DOMINANT', 'OCGNN': 'OCGNN', 'GADNR': 'GADNR', 'CoLA': 'CoLA'}
NEAR = 0.01  # "within 0.01 AP" = the ROPE used throughout


def sg(x, d=3):
    """Signed number in math mode (proper minus sign)."""
    return f'${x:+.{d}f}$'
ORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth', 6: 'sixth'}


# ---------------------------------------------------------------- D-T1 / D-F1: DLG scorecard (frozen results only)
def scorecard_rows():
    prim = base.primary_ap()
    runs = base.real_runs()
    out = []
    for grp, gs in GROUPS:
        for g in gs:
            if g in prim:
                pi, vals = prim[g]
                fo = None
            else:
                vals = {m: base.real_mean(runs, g, m) for m in base.GRAPH_MODELS}
                pi = float(np.mean([r['test_prevalence'] for r in runs[(g, 'DOMINANT')]]))
                fo = max(base.real_mean(runs, g, m) for m in ('IForest', 'ECOD'))
            ok = {m: v for m, v in vals.items() if v is not None}
            dl = max(ok['DLG-Base'], ok['DLG-Aug'])
            nd = {m: v for m, v in ok.items() if not m.startswith('DLG')}
            bm = max(nd, key=nd.get)
            out.append({'group': grp, 'graph': g, 'pi': pi, 'base': ok['DLG-Base'], 'aug': ok['DLG-Aug'], 'lift': dl / pi,
                        'rank': 1 + sum(v > dl for v in nd.values()), 'n_ran': len(nd) + 1, 'best_non': bm, 'best_non_ap': nd[bm],
                        'delta_best': dl - nd[bm], 'delta_dom': ok['DLG-Base'] - ok['DOMINANT'], 'feature_only': fo})
    return out


def scorecard_table(rows):
    body, last = [], None
    for r in rows:
        if r['group'] != last:
            body.append(['\\multicolumn{8}{l}{\\textit{' + r['group'] + '}}'])
            last = r['group']
        body.append([r['graph'], f"{r['pi']:.3f}", f"{r['base']:.3f}", f"{r['aug']:.3f}", f"{r['lift']:.1f}",
                     f"{r['rank']}/{r['n_ran']}", f"{SHORT[r['best_non']]} {r['best_non_ap']:.3f}", sg(r['delta_best']),
                     sg(r['delta_dom'])])
    rows_tex = []
    for b in body:
        rows_tex.append(b[0] if len(b) == 1 else ' & '.join(b))
    head = ['Graph', '$\\pi_{\\mathrm{test}}$', 'DLG-Base', 'DLG-Aug', 'Lift', 'Rank', 'Best other detector (AP)',
            '$\\Delta$ best', '$\\Delta$ DOM']
    tex = ('\\begin{table}[htbp]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}\n'
           '\\caption{DLG scorecard on all 19 graphs (mean test AP over five seeds; frozen primary, external and real-label results). '
           'Lift: AP of the better DLG configuration divided by $\\pi_{\\mathrm{test}}$ (1 = random ranking). Rank: position of the better '
           'DLG configuration among the detectors that ran on the graph (the other DLG configuration not counted). $\\Delta$ best: better '
           'DLG configuration minus the best other detector. $\\Delta$ DOM: DLG-Base minus DOMINANT. LANL-RedTeam uses the historical '
           'input protocol. Feature-only detectors are not included here; see Sections~\\ref{sec:res_real} and \\ref{sec:res_reference}.}\n'
           '\\label{tab:dlg_scorecard}\n\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}Xrrrrr>{\\raggedright\\arraybackslash}p{3.1cm}rr}\n'
           '\\toprule\n' + ' & '.join(head) + ' \\\\\n\\midrule\n')
    for line in rows_tex:
        if line.startswith('\\multicolumn'):
            tex += line.replace('{8}', '{9}') + ' \\\\\n'
        else:
            tex += line + ' \\\\\n'
    return tex + '\\bottomrule\n\\end{tabularx}\n\\end{table}\n'


def scorecard_figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG31.mkdir(parents=True, exist_ok=True)
    marks = {GROUPS[0][0]: ('o', '#1f77b4'), GROUPS[1][0]: ('s', '#2ca02c'), GROUPS[2][0]: ('D', '#9467bd'),
             GROUPS[3][0]: ('^', '#7f7f7f'), GROUPS[4][0]: ('v', '#d62728')}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ys = list(range(len(rows)))[::-1]
    seen = set()
    for y, r in zip(ys, rows):
        mk, c = marks[r['group']]
        lab = r['group'].replace("DLG's", 'DLG\u2019s') if r['group'] not in seen else None
        seen.add(r['group'])
        ax.scatter(r['delta_best'], y, marker=mk, color=c, s=28, zorder=3, label=lab)
    ax.axvspan(-NEAR, NEAR, color='0.88', zorder=0)
    ax.axvline(0, color='0.4', lw=0.8)
    ax.set_yticks(ys, [r['graph'] for r in rows], fontsize=7.5)
    ax.set_xlabel('AP of the better DLG configuration \u2212 AP of the best other detector')
    ax.legend(fontsize=7, frameon=False, loc='lower left')
    fig.tight_layout()
    p = FIG31 / 'fig_dlg_scorecard.pdf'
    fig.savefig(p, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    return p


def scorecard_numbers(rows):
    first = [r['graph'] for r in rows if r['rank'] == 1]
    near = [r['graph'] for r in rows if abs(r['delta_best']) <= NEAR or r['delta_best'] > 0]
    behind = [r for r in rows if r['delta_best'] < -NEAR]
    chain = [r for r in rows if r['group'] == GROUPS[0][0]]
    random_first = [r['graph'] for r in rows if r['rank'] == 1 and r['lift'] < 1.5]
    dom_near = [r for r in rows if abs(r['delta_dom']) <= NEAR]
    leaders = {}
    for r in behind:
        leaders.setdefault(r['best_non'], []).append(r['graph'])
    assert all(r['rank'] > 1 for r in chain), 'text assumes DLG never leads on the blockchain graphs'
    lead_txt = oxford([f"{m} on {oxford(gs)}" for m, gs in sorted(leaders.items(), key=lambda t: -len(t[1]))])
    return {
        'SC_N': str(len(rows)), 'SC_FIRST_N': NUMWORD.get(len(first), str(len(first))), 'SC_FIRST': oxford(first),
        'SC_FIRST_RANDOM': oxford(random_first), 'SC_FIRST_RANDOM_N': NUMWORD.get(len(random_first), str(len(random_first))), 'SC_NEAR_N': NUMWORD.get(len(near), str(len(near))),
        'SC_BEHIND_N': NUMWORD.get(len(behind), str(len(behind))), 'SC_LEADERS': lead_txt,
        'SC_CHAIN': oxford([f"{ORD[r['rank']]} on {r['graph']} ({-r['delta_best']:.3f} AP behind {r['best_non']})" for r in chain]),
        'SC_DOM_NEAR_N': NUMWORD.get(len(dom_near), str(len(dom_near))) if len(dom_near) <= 10 else str(len(dom_near)),
        'SC_DOM_FAR': oxford([f"{r['graph']} ({sg(r['delta_dom'])})" for r in rows if abs(r['delta_dom']) > NEAR]),
    }


# ---------------------------------------------------------------- D3 ladder (results/a31/ablation)
VERDICT = {'practically_equivalent': 'equivalent', 'effect': 'effect', 'undetermined': 'undetermined', None: '--'}
LADDER_ROWS = [('ladder', 'P1_depth', 'V1 $-$ V0', 'Encoder depth: 2 $\\to$ 2+2 GCN layers'),
               ('ladder', 'P2_structure_gcn', 'V2 $-$ V1', 'Remove the structure-decoder GCN layer'),
               ('ladder', 'P3_fixed_fusion', 'V4 $-$ V2', 'Add shallow--deep fusion, weight fixed at 0.5'),
               ('ladder', 'P4_learned_alpha', 'V5 $-$ V4', 'Learn the fusion weight (= DLG-Base)'),
               ('ladder', 'P5_dlg_aug_design', 'V6 $-$ V5', 'DLG-Aug design instead of DLG-Base$^{a}$'),
               ('reference', 'R1_dlg_base_vs_dominant', 'V5 $-$ V0', 'DLG-Base vs.\\ DOMINANT'),
               ('reference', 'R2_dlg_aug_vs_dominant', 'V6 $-$ V0', 'DLG-Aug vs.\\ DOMINANT'),
               ('secondary', 'S1_junction_relu', "V1$'$ $-$ V1", 'ReLU between the two encoder blocks')]


def d3():
    st = read_json(RES31 / 'ablation/ladder_statistics.json')
    binding = read_json(RES31 / 'ablation/preregistration/A31_D3_PREREGISTRATION_BINDING.json')
    status = read_json(RES31 / 'ablation/cell_status.json')
    return st, binding, status


def d3_table(st):
    rows = []
    for fam, key, contrast, factor in LADDER_ROWS:
        m, p = st['views']['main_18'][fam][key], st['views']['primary_13'][fam][key]
        a = re.search(r'P\((.+?) better\)', ' '.join(k for k in m if k.startswith('P(') and 'equivalent' not in k)).group(1)
        ph = m.get('wilcoxon_p_holm', m['wilcoxon_p'])
        rows.append([contrast, factor, sg(m['mean_delta_ap'], 4), f"{m['n_positive']}/{m['n_within_rope']}/{m['n_negative']}",
                     f"{ph:.2f}" + ('' if fam == 'ladder' else '$^{b}$'), f"{m['P(practically equivalent)']:.2f}",
                     VERDICT[m.get('verdict')], VERDICT[p.get('verdict')]])
    return table('tab:ladder', 'Pre-registered ladder ablation from DOMINANT (V0) to DLG-Base (V5) and DLG-Aug (V6): one change per step, '
                 'same exact loss, training loop, hyperparameters, splits and seeds (630 runs, 18 graphs, all completed). '
                 'Unit: graph; $\\Delta$AP is the mean over graphs of the five-seed mean difference. $+/{\\approx}/-$: graphs where the '
                 'later variant is higher by more than 0.01 AP, within $\\pm$0.01, lower by more than 0.01. $p$: two-sided Wilcoxon '
                 'signed-rank, Holm-adjusted within the five ladder steps. P($\\approx$): Bayesian probability that the difference lies '
                 'within $\\pm$0.01 AP. Verdict rules were fixed before the runs: equivalent if P($\\approx$)~$\\ge 0.95$; effect if '
                 '$p < 0.05$ and the Bayesian probability of the better side is $\\ge 0.95$; otherwise undetermined.',
                 'l>{\\raggedright\\arraybackslash}Xrrrrll',
                 ['Contrast', 'Change', '$\\Delta$AP', '$+/{\\approx}/-$', '$p$', 'P($\\approx$)', '18 graphs', '13 primary'],
                 rows, notes=('$^{a}$ DLG-Aug differs from DLG-Base in several components at once (pretrained level-1 input, two-layer '
                              'encoder without fusion); this step is a design comparison, not a single-factor effect. '
                              '$^{b}$ Reference and secondary contrasts are outside the Holm family (uncorrected $p$). '
                              "V1$'$ was an optional secondary variant, declared before the runs."))


def d3_figure():
    """Ladder figure re-drawn for the manuscript from the D3 means (same data as results/a31/ablation/ladder_figure.pdf)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader(open(RES31 / 'ablation/ladder_means_by_graph.csv')))
    real = set(base.REAL)
    order = ['V0', 'V1', 'V2', 'V4', 'V5', 'V6']
    labels = ['V0\nDOMINANT', 'V1\n+ depth', 'V2\n\u2212 struct. GCN', 'V4\n+ fusion 0.5', 'V5\nDLG-Base', 'V6\nDLG-Aug']
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    deltas = []
    for r in rows:
        d = [float(r[v]) - float(r['V0']) for v in order]
        deltas.append(d)
        ax.plot(range(len(order)), d, color='0.7', lw=0.8, ls='--' if r['graph'] in real else '-')
        if max(abs(x) for x in d) > 0.045:
            ax.annotate(r['graph'], (len(order) - 1, d[-1]), xytext=(4, 0), textcoords='offset points', fontsize=6.5,
                        va='center', color='0.35')
    med = np.median(np.array(deltas), axis=0)
    ax.plot(range(len(order)), med, color='black', lw=2, marker='o', label='median over 18 graphs')
    ax.axhspan(-NEAR, NEAR, color='0.9', zorder=0, label='$\\pm$0.01 AP')
    ax.set_xticks(range(len(order)), labels, fontsize=8)
    ax.set_xlim(-0.2, len(order) - 0.2)
    ax.set_ylabel('AP \u2212 AP(V0), five-seed mean')
    ax.legend(fontsize=8, frameon=False, loc='lower left')
    fig.tight_layout()
    FIG31.mkdir(parents=True, exist_ok=True)
    p = FIG31 / 'fig_ladder.pdf'
    fig.savefig(p, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    return p


def d3_numbers(st, binding, status):
    m = st['views']['main_18']
    p13 = st['views']['primary_13']
    lad = m['ladder']
    rows = {r['graph']: r for r in csv.DictReader(open(RES31 / 'ablation/ladder_means_by_graph.csv'))}
    dd = lambda g, a, b: float(rows[g][a]) - float(rows[g][b])  # noqa: E731
    depth = sorted(((g, dd(g, 'V1', 'V0')) for g in rows), key=lambda t: -abs(t[1]))
    big = [(g, d) for g, d in depth if abs(d) > 0.04]
    fw = st['learned_fusion_weight_V5']
    eq = [k for k in ('P2_structure_gcn', 'P3_fixed_fusion', 'P4_learned_alpha') if lad[k]['verdict'] == 'practically_equivalent']
    assert len(eq) == 3 and lad['P1_depth']['verdict'] == 'undetermined', 'D3 text assumes these verdicts'
    assert m['reference']['R1_dlg_base_vs_dominant']['verdict'] == 'practically_equivalent'
    assert m['reference']['R2_dlg_aug_vs_dominant']['verdict'] == 'undetermined'
    assert status['by_status'] == {'success': 630}
    r1, r2 = m['reference']['R1_dlg_base_vs_dominant'], m['reference']['R2_dlg_aug_vs_dominant']
    p5 = lad['P5_dlg_aug_design']
    aug_big = sorted(((g, dd(g, 'V6', 'V5')) for g in rows), key=lambda t: -abs(t[1]))[:2]
    fmt = lambda xs: oxford([f'{g} ({sg(d)})' for g, d in xs])  # noqa: E731
    return {
        'D3_SHA': binding['protocol_sha256'], 'D3_SHA_SHORT': binding['protocol_sha256'][:12],
        'D3_RUNS': str(sum(status['by_status'].values())),
        'D3_P_EQ_MIN': f"{min(lad[k]['P(practically equivalent)'] for k in eq):.3f}",
        'D3_DEPTH_N_WITHIN': str(lad['P1_depth']['n_within_rope']), 'D3_DEPTH_BIG': fmt(big),
        'D3_DEPTH_PEQ': f"{lad['P1_depth']['P(practically equivalent)']:.2f}",
        'D3_FUSION_UNDO': fmt(sorted(((g, dd(g, 'V4', 'V2')) for g in rows if dd(g, 'V1', 'V0') < -0.02 and dd(g, 'V4', 'V2') > 0.01),
                                     key=lambda t: -t[1])),
        'D3_FW_MIN': f"{fw['min']:.2f}", 'D3_FW_MAX': f"{fw['max']:.2f}", 'D3_FW_INIT': f"{fw['initial']:.4f}", 'D3_FW_N': str(fw['n']),
        'D3_R1_PEQ': f"{r1['P(practically equivalent)']:.2f}", 'D3_R1_WITHIN': str(r1['n_within_rope']),
        'D3_R1_P13': f"{p13['reference']['R1_dlg_base_vs_dominant']['P(practically equivalent)']:.2f}",
        'D3_R2_PEQ': f"{r2['P(practically equivalent)']:.2f}", 'D3_R2_POS': str(r2['n_positive']), 'D3_R2_NEG': str(r2['n_negative']),
        'D3_R2_PDOM': f"{r2['P(V0 better)']:.2f}", 'D3_R2_PAUG': f"{r2['P(V6 better)']:.2f}",
        'D3_P5_PEQ': f"{p5['P(practically equivalent)']:.2f}", 'D3_AUG_BIG': fmt(aug_big),
        'D3_S1_PEQ': f"{m['secondary']['S1_junction_relu']['P(practically equivalent)']:.2f}",
    }


def d3_repro():
    """Reproducibility of V0/V5/V6 against the frozen values, split into the 15 graphs with the primary epoch budget and the
    three blockchain graphs whose primary runs used 30/40/40 epochs."""
    import glob
    frozen = {}
    for r in csv.DictReader(open(ROOT / 'projects/benchmark/publication/a16/canonical_selected_run_registry.csv')):
        frozen[(r['dataset'], r['model'], int(r['seed']))] = float(r['pr_auc'])
    for r in csv.DictReader(open(ROOT / 'projects/benchmark/results/a29/real_label/real_label_runs.csv')):
        if r['status'] == 'success':
            frozen[(r['graph'], r['model'], int(r['seed']))] = float(r['pr_auc'])
    name = {'V0': 'DOMINANT', 'V5': 'DLG-Base', 'V6': 'DLG-Aug'}
    chain, other = [], []
    for p in glob.glob(str(ROOT / 'local_storage/benchmark/a31/ablation/*/V[056]/*/result.json')):
        r = json.load(open(p))
        k = (r['graph'], name[r['variant']], r['seed'])
        if k in frozen:
            (chain if r['graph'] in ('Ethereum', 'BSC', 'Polygon') else other).append(abs(r['pr_auc'] - frozen[k]))
    return {'D3_REPRO_N': str(len(other)), 'D3_REPRO_MAX': base.sci_tex(max(other)), 'D3_REPRO_CHAIN_MAX': f'{max(chain):.3f}'}


# ---------------------------------------------------------------- D-T3: DOMINANT vs DLG (results/a31/architecture)
def params():
    rows = list(csv.DictReader(open(RES31 / 'architecture/params_by_graph.csv')))
    diff = {int(r['DLG-Base']) - int(r['DOMINANT']) for r in rows}
    aug = {int(r['DLG-Aug_main']) - int(r['DOMINANT']) for r in rows}
    ratio = [float(r['DLG-Base_over_DOMINANT']) for r in rows]
    assert len(diff) == 1 and len(aug) == 1
    return {'PARAM_DIFF': f'{diff.pop():,}', 'PARAM_AUG_DIFF': f'{-aug.pop():,}', 'PARAM_RATIO_MIN': f'{min(ratio):.3f}',
            'PARAM_RATIO_MAX': f'{max(ratio):.3f}'}


# ---------------------------------------------------------------- abstract, key findings, conclusion pieces
ABSTRACT = (
    'DLG-GNN, a decoupled local-to-global graph neural network, was proposed for supervised fraud detection on blockchain '
    'contract graphs, where it reportedly needed little GPU memory and outperformed baselines. Whether its design carries '
    'over to unsupervised detection, other domains and full-size graphs was untested. We derive two unsupervised '
    'node-level configurations, DLG-Base and DLG-Aug, compute their reconstruction loss exactly without an $N \\times N$ matrix, '
    'and compare them with five established detectors on 19 graphs from blockchain, finance, cybersecurity, social, review and citation '
    'domains. Both configurations ran on every graph; the exact loss matched the dense loss and top alerts on <<DVG_NG_WORD>> '
    'graphs and cut Elliptic\'s peak memory from <<ELL_DENSE_GIB>> to <<ELL_GRAM_GIB>> GiB. DLG ranked in the top group but could '
    'not be separated from DOMINANT. A controlled ablation showed that DLG-Base\'s own components (shallow--deep fusion, its learned '
    'weight and the simpler structure decoder) did not change detection quality measurably: its per-graph differences from '
    'DOMINANT arose with the deeper encoder and cancelled across graphs. DLG-Aug\'s local pretraining moved single graphs both ways '
    'but gave no measurable gain. DLG was far above random where edges carried the anomalies and near random where '
    'anomalous nodes were not unusual. We give guidelines for when to use DLG.')


def elliptic_memory():
    d = read_json(ROOT / 'projects/benchmark/results/a29/dense_vs_gram/Elliptic.json')['families']['DLG-Base']
    return {'ELL_DENSE_GIB': f"{d['dense_A']['peak_allocated_bytes'] / 2 ** 30:.1f}",
            'ELL_GRAM_GIB': f"{d['gram']['peak_allocated_bytes'] / 2 ** 30:.2f}"}


def data_availability():
    return base.data_availability().replace(
        '(directories \\nolinkurl{projects/benchmark/results/a29}, ',
        '(directories \\nolinkurl{projects/benchmark/results/a29}, \\nolinkurl{projects/benchmark/results/a31} (architecture '
        'audit, run-provenance audit, pre-registered ablation), ')


def build_all():
    nums, _sections, tables, appendix, figs = base.build_all()
    rows = scorecard_rows()
    st, binding, status = d3()
    nums.update(scorecard_numbers(rows))
    nums.update(d3_numbers(st, binding, status))
    nums.update(d3_repro())
    nums.update(params())
    nums.update(elliptic_memory())
    nums['PREREG_SHA_SHORT'] = nums['PREREG_SHA'][:12]
    nums['DVG_NG_WORD'] = NUMWORD.get(int(nums['DVG_NG']), nums['DVG_NG']) if nums['DVG_NG'].isdigit() else pending('DVG_NG_WORD')
    nums.update({'KEYWORDS': KEYWORDS, 'FEATURED': FEATURED, 'ABSTRACT': ABSTRACT, 'DATA_AVAILABILITY': data_availability()})
    tables.update({'dlg_scorecard': scorecard_table(rows), 'ladder': d3_table(st)})
    figs = dict(figs)
    figs['fig_dlg_scorecard.pdf'] = scorecard_figure(rows)
    figs['fig_ladder.pdf'] = d3_figure()
    return nums, sections(), tables, appendix, figs


def sections():
    text = (TPL31 / 'sections.tex').read_text()
    return {m.group(1): m.group(2).strip() for m in re.finditer(r'%%% BEGIN (\w+)\n(.*?)%%% END', text, re.S)}
