"""A31-D3 preregistered ladder ablation (protocol: results/a31/ablation/preregistration/A31_D3_PROTOCOL.yaml).

  python a31_ladder_ablation.py smoke                 # label-free synthetic graph, 2 epochs per variant (before the freeze)
  python a31_ladder_ablation.py run GRAPH             # all variants x seeds of one graph (needs the frozen binding)
  python a31_ladder_ablation.py drive [GRAPH ...]     # one subprocess per graph, sequential, protocol order
  python a31_ladder_ablation.py summarize             # runs CSV, cell status, fusion weights
  python a31_ladder_ablation.py analyze               # preregistered ladder statistics + figure

Rules: the frozen 455 primary runs and every A29 value are not changed; these runs are a separate extension.
Labels never enter fit(); test labels are read once after the scores are fixed; failures stay recorded.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a24_common import ROOT, dump, sha, writecsv  # noqa: E402

RESULTS = ROOT / 'projects/benchmark/results/a31/ablation'
LOCAL = ROOT / 'local_storage/benchmark/a31/ablation'
PREREG = RESULTS / 'preregistration'
PROTOCOL = PREREG / 'A31_D3_PROTOCOL.yaml'
BINDING = PREREG / 'A31_D3_PREREGISTRATION_BINDING.json'

PRIMARY13 = ['Cora-Syn', 'CiteSeer-Syn', 'PubMed-Syn', 'Amazon-Syn', 'BitcoinOTC', 'Ethereum', 'BSC', 'Polygon',
             'Elliptic', 'Flickr-Syn', 'Yelp-Syn', 'DGraphFin', 'Reddit-Syn']
REAL5 = ['Weibo', 'Reddit-Real', 'Tolokers', 'Amazon-Fraud', 'YelpChi']
GRAPHS = PRIMARY13 + REAL5
MINIMUM11 = ['Cora-Syn', 'CiteSeer-Syn', 'PubMed-Syn', 'Amazon-Syn', 'Elliptic', 'Ethereum', 'BSC', 'Polygon',
             'Weibo', 'Tolokers', 'Amazon-Fraud']
VARIANTS = ['V0', 'V1', 'V2', 'V4', 'V5', 'V6', 'V1p']          # V1p = secondary (V1 + junction ReLU)
LADDER_PAIRS = [('P1_depth', 'V1', 'V0'), ('P2_structure_gcn', 'V2', 'V1'), ('P3_fixed_fusion', 'V4', 'V2'),
                ('P4_learned_alpha', 'V5', 'V4'), ('P5_dlg_aug_design', 'V6', 'V5')]
REFERENCE_PAIRS = [('R1_dlg_base_vs_dominant', 'V5', 'V0'), ('R2_dlg_aug_vs_dominant', 'V6', 'V0')]
SECONDARY_PAIRS = [('S1_junction_relu', 'V1p', 'V1')]
SEEDS = [42, 43, 44, 45, 46]
EPOCH = 50
ROPE, BAYES_SEED = 0.01, 20261123
BOUND_FILES = ['projects/benchmark/scripts/a31_ladder_ablation.py', 'projects/benchmark/scripts/a29_models.py',
               'projects/benchmark/scripts/a24_inputs.py', 'src/gog_fraud/models/pygod/ladder_variants.py',
               'src/gog_fraud/models/pygod/shared_reconstruction.py', 'src/gog_fraud/models/pygod/dlg_base.py',
               'src/gog_fraud/models/pygod/dlg_full_base.py', 'src/gog_fraud/models/pygod/exact_reconstruction.py',
               'src/gog_fraud/models/pygod/sparse_message.py', 'tests/benchmark/a31/test_ladder_variants.py']


def make_variant(v, epoch=EPOCH):
    """V0/V5/V6 = benchmark factory unchanged; V1/V2/V4/V1p = SharedLadderDLG with the same backend settings as DLG-Base."""
    from a29_models import make
    if v == 'V0':
        return make('DOMINANT', epoch=epoch)
    if v == 'V5':
        return make('DLG-Base', epoch=epoch)
    if v == 'V6':
        return make('DLG-Aug', epoch=epoch)
    from gog_fraud.models.pygod.ladder_variants import LADDER, SharedLadderDLG
    return SharedLadderDLG(epoch=epoch, gpu=0, batch_size=0, verbose=0, message_backend='sparse_fused',
                           reconstruction_backend='exact_sparse', gradient_checkpointing=False, score_chunk_size=8192,
                           **LADDER[v])


def fusion_weight(v, det):
    m = getattr(det, 'model', None)
    if m is None or v in ('V0', 'V6'):
        return None
    if hasattr(m, 'fusion_weight'):
        return m.fusion_weight()
    import torch
    return float(torch.sigmoid(m.alpha.detach()))  # V5: learned sigmoid(alpha)


def n_params(det):
    m = getattr(det, 'model', None)
    return None if m is None else int(sum(p.numel() for p in m.parameters()))


def check_binding():
    if not BINDING.exists():
        sys.exit('protocol not frozen: run a31_preregister.py first')
    b = json.loads(BINDING.read_text())
    assert sha(PROTOCOL) == b['protocol_sha256'], 'protocol file changed after the freeze'
    changed = [f for f, h in b['bound_file_sha256'].items() if sha(ROOT / f) != h]
    if changed:
        sys.exit(f'bound files changed after the freeze: {changed} (amend the preregistration first)')
    return b


def load(g):
    from a29_models import load_primary, load_real
    return load_real(g) if g in REAL5 else load_primary(g)


def run_graph(g):
    b = check_binding()
    from a29_models import run
    data, y, masks = load(g)
    for v in VARIANTS:
        for s in SEEDS:
            folder = LOCAL / g / v / str(s)
            if (folder / 'result.json').exists():
                continue
            det = make_variant(v)
            r = run(v, data, y, masks[s], s, folder, epoch=EPOCH,
                    extra={'graph': g, 'variant': v, 'protocol_sha256': b['protocol_sha256']}, detector=det)
            d = r.pop('_det', None)
            if r['status'] == 'success':
                r['fusion_weight_local'] = fusion_weight(v, d)
                r['n_params'] = n_params(d)
                dump(folder / 'result.json', r)
            print(g, v, s, r['status'], 'AP', r.get('pr_auc'), 'w', r.get('fusion_weight_local'),
                  'fit', round(r.get('fit_seconds') or 0, 1), flush=True)
            del d, det


def drive(graphs, cap_hours=8.0):
    """Sequential, one process per graph (fresh CUDA context). A process that dies is restarted for the remaining
    cells; a cell that kills its process twice is recorded with the observed status and skipped."""
    check_binding()
    out = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
    assert 'RTX 3090' in out, f'RTX 3090 not visible: {out}'
    for g in graphs:
        tries = {}
        while True:
            todo = [(v, s) for v in VARIANTS for s in SEEDS if not (LOCAL / g / v / str(s) / 'result.json').exists()]
            if not todo:
                break
            v, s = todo[0]
            tries[(v, s)] = tries.get((v, s), 0) + 1
            if tries[(v, s)] > 2:
                dump(LOCAL / g / v / str(s) / 'result.json', {'graph': g, 'variant': v, 'model': v, 'seed': s,
                                                              'status': last_status, 'returncode': rc,
                                                              'note': 'process died twice on this cell'})
                continue
            t = time.time()
            print(time.strftime('%H:%M:%S'), 'start', g, 'next cell', v, s, flush=True)
            # host-RAM cap on the child only (WSL freezes instead of OOM-killing); the driver survives a kill
            cap = ['systemd-run', '--user', '--scope', '--quiet', '-p', 'MemoryMax=17G', '-p', 'MemorySwapMax=6G']
            try:
                rc = subprocess.run(cap + [sys.executable, '-u', __file__, 'run', g], timeout=cap_hours * 3600).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
            last_status = 'TIMEOUT_OBSERVED' if rc == 'timeout' else ('HOST_OOM' if rc in (-9, 137) else 'CRASH')
            print(time.strftime('%H:%M:%S'), 'end', g, 'rc', rc, 'minutes', round((time.time() - t) / 60, 1), flush=True)


def collect():
    from a29_common import read_json
    out = []
    for g in GRAPHS:
        for v in VARIANTS:
            for s in SEEDS:
                p = LOCAL / g / v / str(s) / 'result.json'
                out.append(read_json(p) if p.exists() else {'graph': g, 'variant': v, 'seed': s, 'status': 'NOT_RUN'})
    return out


def summarize():
    rs = collect()
    keep = ['graph', 'variant', 'seed', 'status', 'pr_auc', 'roc_auc', 'P_at_1pct', 'lift_1pct', 'P_at_5pct',
            'lift_5pct', 'test_prevalence', 'val_ap', 'fusion_weight_local', 'n_params', 'fit_seconds',
            'peak_allocated_bytes', 'peak_reserved_bytes', 'exceeds_physical_vram', 'score_sd', 'raw_score_sha256',
            'protocol_sha256', 'error']
    writecsv(RESULTS / 'ablation_runs.csv', [{k: r.get(k) for k in keep} for r in rs])
    status = {}
    for r in rs:
        status.setdefault(r['status'], 0)
        status[r['status']] += 1
    alpha = [{k: r.get(k) for k in ('graph', 'seed', 'fusion_weight_local')} for r in rs
             if r.get('variant') == 'V5' and r.get('status') == 'success']
    if alpha:
        writecsv(RESULTS / 'learned_fusion_weight_V5.csv', alpha)
    dump(RESULTS / 'cell_status.json', {'cells_planned': len(GRAPHS) * len(VARIANTS) * len(SEEDS), 'by_status': status})
    print(status)


def bayes_signed_rank(z, rope=ROPE, draws=50_000, seed=BAYES_SEED):
    """Identical to a29_rank_statistics.bayes_signed_rank (Benavoli et al. 2017; prior pseudo-observation at 0)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    z = np.concatenate([[0.0], np.asarray(z, float)])
    s = z[:, None] + z[None, :]
    left, mid, right = (s < -2 * rope), (np.abs(s) <= 2 * rope), (s > 2 * rope)
    w = rng.dirichlet(np.ones(len(z)), size=draws)
    tl = np.einsum('di,ij,dj->d', w, left, w)
    tm = np.einsum('di,ij,dj->d', w, mid, w)
    tr = np.einsum('di,ij,dj->d', w, right, w)
    win = np.argmax(np.stack([tl, tm, tr], 1), 1)
    return {'P_left_better': float((win == 0).mean()), 'P_rope': float((win == 1).mean()), 'P_right_better': float((win == 2).mean())}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def classify(p_holm, bayes, direction_better):
    """Preregistered verdict for one step (see protocol 'decision_rules')."""
    if bayes['P_rope'] >= 0.95:
        return 'practically_equivalent'
    if p_holm is not None and p_holm < 0.05 and bayes[direction_better] >= 0.95:
        return 'effect'
    return 'undetermined'


def pair_stats(means, a, b, graphs):
    import numpy as np
    from scipy.stats import wilcoxon
    gs = [g for g in graphs if (g, a) in means and (g, b) in means]
    z = np.array([means[(g, a)] - means[(g, b)] for g in gs])
    if len(z) == 0:
        return {'n_graphs': 0}
    p = 1.0 if np.all(z == 0) else float(wilcoxon(z, alternative='two-sided', zero_method='wilcox').pvalue)
    bs = bayes_signed_rank(z)
    return {'n_graphs': len(gs), 'graphs_used': gs, 'graphs_dropped': [g for g in graphs if g not in gs],
            'mean_delta_ap': float(z.mean()), 'median_delta_ap': float(np.median(z)),
            'n_positive': int((z > ROPE).sum()), 'n_within_rope': int((np.abs(z) <= ROPE).sum()),
            'n_negative': int((z < -ROPE).sum()), 'wilcoxon_p': p,
            f'P({a} better)': bs['P_right_better'], 'P(practically equivalent)': bs['P_rope'],
            f'P({b} better)': bs['P_left_better'], '_bayes': bs,
            'per_graph_delta': {g: float(d) for g, d in zip(gs, z)}}


def analyze():
    import numpy as np
    rs = collect()
    ok = [r for r in rs if r.get('status') == 'success']
    means, n_ok, seed_ap = {}, {}, {}
    for g in GRAPHS:
        for v in VARIANTS:
            aps = {r['seed']: r['pr_auc'] for r in ok if r['graph'] == g and r['variant'] == v}
            n_ok[(g, v)] = len(aps)
            if len(aps) >= 3:  # preregistered: a graph-variant cell needs >= 3 successful seeds
                means[(g, v)] = float(np.mean(list(aps.values())))
                seed_ap[(g, v)] = aps
    out = {'protocol_sha256': json.loads(BINDING.read_text())['protocol_sha256'], 'unit': 'graph (mean AP over successful seeds)',
           'rope_ap': ROPE, 'views': {}}
    for view, graphs in (('main_18', GRAPHS), ('primary_13', PRIMARY13), ('real_5', REAL5)):
        res = {}
        for fam, pairs, correct in (('ladder', LADDER_PAIRS, True), ('reference', REFERENCE_PAIRS, False),
                                    ('secondary', SECONDARY_PAIRS, False)):
            st = {name: pair_stats(means, a, b, graphs) for name, a, b in pairs}
            if correct:
                names = [n for n, *_ in pairs if st[n]['n_graphs'] > 0]
                for n, p in zip(names, holm([st[n]['wilcoxon_p'] for n in names])):
                    st[n]['wilcoxon_p_holm'] = p
            for name, a, b in pairs:
                s = st[name]
                if s['n_graphs'] == 0:
                    continue
                if view != 'real_5':  # real_5: descriptive only (n = 5)
                    ph = s.get('wilcoxon_p_holm', s['wilcoxon_p'])
                    better = 'P_right_better' if s['mean_delta_ap'] >= 0 else 'P_left_better'
                    s['verdict'] = classify(ph, s['_bayes'], better)
                s.pop('_bayes')
            res[fam] = st
        out['views'][view] = res
    # per-graph seed-paired differences for each ladder step (descriptive)
    paired = []
    for name, a, b in LADDER_PAIRS + REFERENCE_PAIRS + SECONDARY_PAIRS:
        for g in GRAPHS:
            if (g, a) in seed_ap and (g, b) in seed_ap:
                common = sorted(set(seed_ap[(g, a)]) & set(seed_ap[(g, b)]))
                d = np.array([seed_ap[(g, a)][s] - seed_ap[(g, b)][s] for s in common])
                sd = float(d.std(ddof=1)) if len(d) > 1 else None
                paired.append({'pair': name, 'graph': g, 'n_seeds': len(d), 'mean_delta_ap': float(d.mean()),
                               'sd_delta_ap': sd})
    writecsv(RESULTS / 'ladder_paired_by_graph.csv', paired)
    writecsv(RESULTS / 'ladder_means_by_graph.csv',
             [{'graph': g, **{v: means.get((g, v)) for v in VARIANTS}, **{f'n_{v}': n_ok[(g, v)] for v in VARIANTS}}
              for g in GRAPHS])
    out['reproducibility_vs_frozen'] = reproducibility(seed_ap)
    w = [r['fusion_weight_local'] for r in ok if r['variant'] == 'V5' and r.get('fusion_weight_local') is not None]
    if w:
        out['learned_fusion_weight_V5'] = {'n': len(w), 'min': float(min(w)), 'median': float(np.median(w)),
                                           'max': float(max(w)), 'initial': float(1 / (1 + np.exp(-0.5)))}
    dump(RESULTS / 'ladder_statistics.json', out)
    figure(means)
    print(json.dumps({v: {f: {n: s.get('verdict') for n, s in st.items()} for f, st in r.items()}
                      for v, r in out['views'].items()}, indent=1))


def reproducibility(seed_ap):
    """V0/V5/V6 re-runs against the frozen values (primary registry; A29 real-label runs). Descriptive only."""
    import csv
    name = {'V0': 'DOMINANT', 'V5': 'DLG-Base', 'V6': 'DLG-Aug'}
    frozen = {}
    for r in csv.DictReader((ROOT / 'projects/benchmark/publication/a16/canonical_selected_run_registry.csv').open()):
        frozen[(r['dataset'], r['model'], int(r['seed']))] = float(r['pr_auc'])
    for r in csv.DictReader((ROOT / 'projects/benchmark/results/a29/real_label/real_label_runs.csv').open()):
        if r['status'] == 'success':
            frozen[(r['graph'], r['model'], int(r['seed']))] = float(r['pr_auc'])
    out = {}
    for v, m in name.items():
        diffs = [abs(ap - frozen[(g, m, s)]) for (g, vv), aps in seed_ap.items() if vv == v
                 for s, ap in aps.items() if (g, m, s) in frozen]
        out[v] = {'frozen_model': m, 'n_matched_runs': len(diffs), 'max_abs_delta_ap': max(diffs) if diffs else None,
                  'n_identical': int(sum(d == 0 for d in diffs))}
    return out


def figure(means):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    order = ['V0', 'V1', 'V2', 'V4', 'V5', 'V6']
    labels = ['V0\nDOMINANT', 'V1\n+depth', 'V2\n−struct GCN', 'V4\n+fusion 0.5', 'V5\nDLG-Base', 'V6\nDLG-Aug']
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for g in GRAPHS:
        if all((g, v) in means for v in order):
            base = means[(g, 'V0')]
            ax.plot(range(len(order)), [means[(g, v)] - base for v in order], color='0.75', lw=0.8,
                    ls='--' if g in REAL5 else '-')
    med = [np.median([means[(g, v)] - means[(g, 'V0')] for g in GRAPHS if (g, v) in means and (g, 'V0') in means])
           for v in order]
    ax.plot(range(len(order)), med, color='black', lw=2, marker='o', label='median over graphs')
    ax.axhspan(-ROPE, ROPE, color='0.9', zorder=0, label='±0.01 AP')
    ax.set_xticks(range(len(order)), labels, fontsize=8)
    ax.set_ylabel('AP − AP(V0), mean over seeds')
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS / 'ladder_figure.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(RESULTS / 'ladder_figure.png', dpi=200)


def smoke():
    """Label-free check that every variant trains on the GPU (synthetic graph, 2 epochs). No benchmark data, no labels."""
    from a29_common import pin_3090
    pin_3090()
    import torch
    from torch_geometric.data import Data
    from torch_geometric.utils import to_undirected
    g = torch.Generator().manual_seed(0)
    n = 5000
    ei = torch.randint(0, n, (2, n * 5), generator=g)
    ei = to_undirected(ei[:, ei[0] != ei[1]], num_nodes=n)
    data = Data(x=torch.randn(n, 64, generator=g), edge_index=ei, num_nodes=n)
    rows = []
    for v in VARIANTS:
        torch.manual_seed(42)
        torch.cuda.reset_peak_memory_stats()
        det = make_variant(v, epoch=2)
        d = Data(x=data.x.clone(), edge_index=data.edge_index.clone(), num_nodes=n)  # DLG-Aug writes into data.x
        det.fit(d)
        s = det.decision_function(d)
        rows.append({'variant': v, 'finite': bool(torch.isfinite(s).all()), 'n_params': n_params(det),
                     'fusion_weight_local': fusion_weight(v, det), 'loss': det.loss_history_,
                     'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'class': type(det).__name__,
                     'model_class': type(det.model).__name__})
        print(rows[-1], flush=True)
    dump(RESULTS / 'smoke_synthetic.json', {'graph': 'synthetic random, N=5000, 64 N(0,1) features, generator seed 0',
                                            'epochs': 2, 'gpu': torch.cuda.get_device_name(0), 'rows': rows})


if __name__ == '__main__':
    RESULTS.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    if cmd == 'smoke':
        smoke()
    elif cmd == 'run':
        from a29_common import pin_3090  # noqa: F401  (a29_models pins the 3090 on import)
        run_graph(sys.argv[2])
    elif cmd == 'drive':
        drive(sys.argv[2:] or GRAPHS)
    elif cmd == 'summarize':
        summarize()
    elif cmd == 'analyze':
        analyze()
