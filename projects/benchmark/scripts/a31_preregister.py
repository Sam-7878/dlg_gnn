"""A31-D3 pre-registration. Run once, BEFORE any D3 benchmark metric exists (only the label-free synthetic smoke test may precede it).

Writes results/a31/ablation/preregistration/A31_D3_PROTOCOL.yaml and a binding file with its SHA-256, the git HEAD,
the working-tree state and the SHA-256 of every file that executes it. a31_ladder_ablation.py refuses to run if any
bound file changes; a change requires a written amendment first (A31 work order, rule 2).
"""
import subprocess
import sys
import time

import yaml

from a31_ladder_ablation import (BINDING, BOUND_FILES, GRAPHS, LADDER_PAIRS, MINIMUM11, PREREG, PRIMARY13, PROTOCOL,
                                 REAL5, REFERENCE_PAIRS, SECONDARY_PAIRS, SEEDS, VARIANTS)
from a24_common import ROOT, dump, sha

if BINDING.exists():
    sys.exit(f'already frozen: {BINDING} (write an amendment instead of re-freezing)')
PREREG.mkdir(parents=True, exist_ok=True)

protocol = {
    'title': 'A31-D3 preregistered ladder ablation between DOMINANT and DLG-Base / DLG-Aug',
    'approved': '2026-12-07, author decisions after A31_STORYLINE.md: variants V0, V1, V2, V4, V5, V6; V3 replaced by the '
                'equivalence test; V7 dropped; V1p optional; graphs = default 18. Recorded in publication/a31/A31_SUBMISSION_RECEIPTS.md',
    'frozen_rules': 'The 455 primary runs, the 91-pair matrix, primary means and ranks, and every A29 extension value are not '
                    'changed. D3 results are a separate extension table/figure for RQ3. Variants or graphs are not added or '
                    'removed after results are seen; any change needs a written amendment before further runs.',
    'labels': 'Labels never enter fit(). Test labels are read once after scores are fixed. No sign flips.',
    'device': 'RTX 3090 pinned by UUID GPU-ab53069a-3217-ee09-80f8-748b5fdbd156; one job at a time on the GPU; '
              'nvidia-smi -L checked before the drive.',
    'common_config': {
        'training': 'SharedFullGraphMixin.fit: Adam, lr 0.004, weight_decay 0, full graph, 50 epochs, exact_sparse Gram loss '
                    '(0.5 * ||x - x_hat||_2 + 0.5 * ||A - Z Z^T||_2 per node, mean over nodes), sparse_fused messages, '
                    'hid_dim 64, num_layers 4, dropout 0, ReLU, score_chunk_size 8192, no gradient checkpointing',
        'scores': 'decision_function after training (same as primary)',
        'seeds': SEEDS,
        'data': 'primary graphs: a24_inputs.load_input (frozen tensors, hash-checked, primary seed splits); '
                'real-label graphs: a29_models.load_real (A29-08 frozen npz, 50/50 stratified val/test per seed)',
    },
    'variants': {
        'V0': 'DOMINANT: SharedDOMINANT (benchmark class unchanged): 2-layer GCN encoder, 2-layer GCN attribute decoder, '
              '1 GCN layer before the inner product',
        'V1': 'SharedLadderDLG(mix=0, struct_gcn=True): DLG-Base encoder (2-layer GCN block -> 2-layer GCN block on the same '
              'graph, no activation at the junction), z = z_global, 2-layer GCN attribute decoder, DOMINANT structure GCN '
              '(1 layer) before the inner product. Isolates encoder depth vs V0',
        'V2': 'SharedLadderDLG(mix=0, struct_gcn=False): V1 without the structure GCN (inner product on z_global). Identical to '
              'DLG-Base with sigmoid(alpha) = 0 (the dropped V3; proven by tests/benchmark/a31)',
        'V4': 'SharedLadderDLG(mix=0.5): DLG-Base with the fusion weight fixed at 0.5 (no trainable alpha)',
        'V5': 'DLG-Base: SharedDLGBase (benchmark class unchanged), learned fusion sigmoid(alpha), initial alpha 0.5 '
              '(sigmoid 0.6225); the final sigmoid(alpha) is recorded per graph and seed',
        'V6': 'DLG-Aug: SharedDLGFull (benchmark class unchanged), level-1 GCN autoencoder pretrained 20 epochs, frozen '
              'embedding concatenated to x, 2-layer encoder, 2-layer attribute decoder, inner product',
        'V1p': 'SECONDARY (the optional V1-prime, included): V1 with a ReLU at the junction, i.e. the encoder is a plain '
               '4-layer GCN. Answers whether the missing junction activation matters. Not part of the ladder family',
        'execution_order': VARIANTS,
        'not_run': {'V3': 'replaced by the exact equivalence test (V3 == V2)', 'V7': 'capacity difference negligible: '
                    'DLG-Base has +4,161 parameters vs DOMINANT on every graph (results/a31/architecture)'},
    },
    'graphs': {
        'main_18': GRAPHS,
        'primary_13': PRIMARY13,
        'real_5': REAL5,
        'not_included': 'LANL-RedTeam (not part of the approved 18-graph set)',
        'minimum_11_fallback': MINIMUM11,
        'fallback_rule': 'Only if the total D3 budget (below) is exhausted before all 18 graphs finish: the analysis is run on '
                         'the graphs completed, and the main view becomes the minimum 11 if all 11 are complete. The decision '
                         'and its date are recorded; graphs are never dropped because of their results.',
    },
    'metrics': {
        'primary': 'test AP (average precision; A24 evaluate_scores)',
        'secondary': ['ROC-AUC', 'P@1%', 'lift@1%', 'P@5%', 'lift@5%'],
        'recorded': ['val AP', 'fit seconds', 'peak CUDA allocated/reserved', 'parameter count',
                     'fusion weight on z_local (V4 fixed, V5 learned)', 'score SD', 'raw score SHA-256 (scores kept internal)'],
    },
    'analysis': {
        'unit': 'graph; per graph and variant the mean test AP over successful seeds',
        'ladder_family': [{'id': n, 'contrast': f'{a} - {b}'} for n, a, b in LADDER_PAIRS],
        'ladder_note': 'P5 (V6 - V5) compares two designs that differ in several components (pretrained level-1 embedding, '
                       '2-layer encoder without fusion); it is reported as a design comparison, not a single-factor effect',
        'reference_contrasts': [{'id': n, 'contrast': f'{a} - {b}'} for n, a, b in REFERENCE_PAIRS],
        'secondary_contrasts': [{'id': n, 'contrast': f'{a} - {b}'} for n, a, b in SECONDARY_PAIRS],
        'tests': 'two-sided Wilcoxon signed-rank across graphs (scipy, zero_method wilcox; p = 1 if all differences are 0), '
                 'Holm correction within the 5 ladder contrasts per view; reference and secondary contrasts uncorrected and '
                 'labelled as such. Bayesian signed-rank (Benavoli et al. 2017; same code as A29-07) with ROPE 0.01 AP, '
                 '50,000 Dirichlet draws, seed 20261123',
        'views': {'main_18': 'decision view', 'primary_13': 'sensitivity', 'real_5': 'descriptive only (n = 5): no verdict'},
        'per_graph': 'seed-paired AP differences per graph and contrast (mean, SD over 5 seeds), descriptive',
        'figure': 'ladder figure: per-graph AP - AP(V0) along V0, V1, V2, V4, V5, V6 (real-label graphs dashed), '
                  'median over graphs, ROPE band',
        'reproducibility_check': 'V0, V5, V6 re-runs compared with the frozen primary registry and A29 real-label runs '
                                 '(max |delta AP|, identical count). Descriptive; frozen values stay the reported values',
    },
    'decision_rules': {
        'practically_equivalent': 'Bayesian P(within ROPE) >= 0.95',
        'effect': 'otherwise, Holm-adjusted Wilcoxon p < 0.05 AND Bayesian P(the better side) >= 0.95, where the better side is '
                  'the sign of the mean difference',
        'undetermined': 'all other cases',
        'attribution': 'The step(s) that account for the DLG-Base vs DOMINANT difference (R1) are the ladder contrasts with '
                       'verdict effect. If no step is an effect and R1 is practically equivalent or undetermined, the paper '
                       'states that the DLG-specific components did not change detection quality measurably. '
                       'Results are reported whatever their direction, including "DLG-Base adds nothing beyond depth".',
    },
    'missing_data': {
        'cell': 'Every (graph, variant, seed) keeps a result.json with its status (success, GPU_OOM, ERROR, HOST_OOM, CRASH, '
                'TIMEOUT_OBSERVED). Failures are not retried with a different configuration.',
        'concurrency': 'A failure caused by another GPU job running at the same time is archived as attempt1_* and the cell is '
                       're-run alone; both records are kept and disclosed.',
        'process_death': 'A cell whose process dies is restarted once; a second death records the observed status.',
        'graph_variant_mean': 'needs >= 3 successful seeds; otherwise the graph is dropped from every contrast involving that '
                              'variant and listed as dropped',
        'caps': '8 h wall clock per graph process; host RAM 17 GiB (+6 GiB swap) per graph process via systemd-run; '
                'whole D3 budget 24 GPU-h (expected 6-9 h)',
    },
    'execution_plan': 'Step 0 (before freeze): equivalence tests + label-free synthetic smoke test. Step 1: freeze this protocol. '
                      'Step 2: drive all 18 graphs in the listed order (small graphs first, Reddit-Syn last among primary, '
                      'then the real-label graphs) under a host-RAM cap, hourly progress reports. Step 3: summarize, analyze, figure.',
}

PROTOCOL.write_text(yaml.safe_dump(protocol, sort_keys=False, allow_unicode=True, width=140))
git = lambda *a: subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
dump(BINDING, {
    'status': 'FROZEN_BEFORE_D3_BENCHMARK_METRICS',
    'frozen_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'git_head': git('rev-parse', 'HEAD'),
    'working_tree_changes': git('status', '--porcelain').splitlines(),
    'protocol_sha256': sha(PROTOCOL),
    'bound_file_sha256': {f: sha(ROOT / f) for f in BOUND_FILES},
    'primary_registry_sha256': sha(ROOT / 'projects/benchmark/publication/a16/canonical_selected_run_registry.csv'),
    'a29_real_label_runs_sha256': sha(ROOT / 'projects/benchmark/results/a29/real_label/real_label_runs.csv'),
    'pre_freeze_evidence': ['tests/benchmark/a31 (equivalence + ladder tests) passed',
                            'results/a31/ablation/smoke_synthetic.json (label-free)'],
})
print('A31-D3 protocol frozen', sha(PROTOCOL))
