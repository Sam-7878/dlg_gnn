"""A31-D1 architecture audit: DOMINANT vs DLG-Base vs DLG-Aug, read from the instantiated networks (not from docstrings).

The networks are built exactly as the benchmark built them (a29_models.make / shared_reconstruction.Shared*):
  DOMINANT -> ExactDOMINANTBase, DLG-Base -> ExactDLGBase, DLG-Aug -> ExactDLGFullBase + level-1 pretraining encoder,
all with the SparseFusedGCN backbone (a subclass of torch_geometric.nn.GCN), hid_dim 64, num_layers 4, dropout 0, ReLU,
weight 0.5, sigmoid_s False. Nothing is trained; the script only instantiates modules on the CPU.

Outputs (results/a31/architecture/):
  architecture_manifest.json  module trees, GCN layer counts and dimensions, defaults, receptive fields, source hashes
  params_by_graph.csv         trainable parameters per model for the input dimension F of each of the 19 graphs
  dlg_vs_dominant.md          the comparison table for the manuscript (section 3.2)
  python a31_architecture_audit.py
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a29_common import ROOT, RESULTS  # noqa: E402

# Same import paths as a29_common.pin_3090(), without touching CUDA (this audit runs on the CPU only).
for _p in (ROOT / 'local_storage/benchmark/a24/deps', ROOT, ROOT / 'src'):
    sys.path.insert(0, str(_p))

OUT = ROOT / 'projects/benchmark/results/a31/architecture'
SRC = ROOT / 'src/gog_fraud/models/pygod'
A28 = ROOT / 'projects/benchmark/papers/a28/applsci/DLG-Benchmark_A28_AppliedSciences.tex'


def graph_dims():
    """Input feature dimension F of the 14 primary/external graphs (A28 Table 1) and the 5 real-label graphs."""
    tex = A28.read_text()
    block = tex[tex.index(r'\textbf{Dim ($d$)}'):]
    block = block[:block.index(r'\bottomrule')]
    dims = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.split('&')]
        if len(cells) < 4 or not re.search(r'\d', cells[3]):
            continue
        name = re.sub(r'\$\^?\\?[a-z]*\$|\\textsuperscript\{[^}]*\}|[\^\$\\{}]|dagger', '', cells[0]).strip()
        dims[name] = int(re.sub(r'[^0-9]', '', cells[3]))
    real = json.loads((RESULTS / 'real_label/DATASETS_A29.json').read_text())
    for g, rec in (real.items() if isinstance(real, dict) else []):
        if isinstance(rec, dict) and 'F' in rec:
            dims[g] = int(rec['F'])
    return dims


def gcn_info(m):
    convs = list(m.convs)
    return {'class': type(m).__name__, 'layers': len(convs), 'in': convs[0].in_channels, 'out': convs[-1].out_channels,
            'hidden': m.hidden_channels, 'act': type(m.act).__name__ if m.act is not None else None, 'dropout': float(m.dropout.p),
            'norm': [type(n).__name__ for n in m.norms]}


def params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(F):
    import torch
    from gog_fraud.models.pygod.shared_reconstruction import ExactDLGBase, ExactDLGFullBase, ExactDOMINANTBase
    from gog_fraud.models.pygod.sparse_message import SparseFusedGCN
    common = dict(hid_dim=64, num_layers=4, dropout=0.0, act=torch.nn.functional.relu, sigmoid_s=False, backbone=SparseFusedGCN)
    dom = ExactDOMINANTBase(in_dim=F, **common)
    base = ExactDLGBase(in_dim=F, alpha=0.5, **common)
    aug = ExactDLGFullBase(in_dim=F + 64, orig_dim=F, **common)
    l1_enc = SparseFusedGCN(in_channels=F, hidden_channels=64, num_layers=2, out_channels=64)  # SharedDLGFull._pretrain_level1
    l1_dec = torch.nn.Linear(64, F)
    return dom, base, aug, l1_enc, l1_dec


def receptive(dom, base, aug, l1):
    """Hops of graph propagation behind each output (number of GCN layers on the path from the input)."""
    de, da, ds = (len(dom.shared_encoder.convs), len(dom.attr_decoder.convs), len(dom.struct_decoder.nn.convs))
    bl, bg, ba = (len(base.local_encoder.convs), len(base.global_encoder.convs), len(base.attr_decoder.convs))
    ae, aa, al = (len(aug.encoder.convs), len(aug.attr_decoder.convs), len(l1.convs))
    return {
        'DOMINANT': {'embedding_z': de, 'structure_latent (inner-product input)': de + ds, 'attribute_reconstruction': de + da},
        'DLG-Base': {'z_local': bl, 'z_global': bl + bg, 'fused z = s*z_local+(1-s)*z_global': f'mix of {bl} and {bl + bg}',
                     'structure_latent (inner-product input)': f'mix of {bl} and {bl + bg}',
                     'attribute_reconstruction': f'mix of {bl + ba} and {bl + bg + ba}'},
        'DLG-Aug': {'level1_embedding (frozen input)': al, 'embedding_z': f'{ae} on [x | level1] = up to {al + ae}',
                    'structure_latent (inner-product input)': f'up to {al + ae}', 'attribute_reconstruction': f'up to {al + ae + aa}'},
    }


def main():
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    dims = graph_dims()
    Fref = dims.get('Cora-Syn', 1433)
    dom, base, aug, l1_enc, l1_dec = build(Fref)
    from pygod.nn import dominant as pygod_dominant
    from gog_fraud.models.pygod import dlg as dlg_mod, dlg_full as dlg_full_mod
    sigma0 = float(torch.sigmoid(torch.tensor(0.5)))
    manifest = {
        'reference_input_dim_F': Fref,
        'backbone': 'gog_fraud.models.pygod.sparse_message.SparseFusedGCN (subclass of torch_geometric.nn.GCN)',
        'DOMINANT': {'class': 'ExactDOMINANTBase(StableDOMINANTBase(pygod DOMINANTBase))',
                     'shared_encoder': gcn_info(dom.shared_encoder), 'attr_decoder': gcn_info(dom.attr_decoder),
                     'struct_decoder_gnn_before_inner_product': gcn_info(dom.struct_decoder.nn),
                     'layer_split_rule': 'pygod: encoder floor(L/2), attribute decoder ceil(L/2), structure decoder ceil(L/2)-1 GNN layers then Z Z^T',
                     'params_at_reference_F': params(dom)},
        'DLG-Base': {'class': 'ExactDLGBase(DLGBase)', 'local_encoder': gcn_info(base.local_encoder),
                     'global_encoder': gcn_info(base.global_encoder), 'attr_decoder': gcn_info(base.attr_decoder),
                     'struct_decoder': 'no GNN layer: inner product of the fused z',
                     'fusion': 'z = sigmoid(alpha)*z_local + (1-sigmoid(alpha))*z_global, alpha a learned scalar',
                     'alpha_init': float(base.alpha.detach()), 'sigmoid_alpha_init': round(sigma0, 4),
                     'same_edge_index_for_both_encoders': True,
                     'activation_between_local_and_global_encoder': 'none (PyG GCN applies no activation after its last layer); '
                                                                     'verified in tests/benchmark/a31/test_dlg_structure_equivalence.py',
                     'params_at_reference_F': params(base)},
        'DLG-Aug': {'class': 'ExactDLGFullBase(DLGFullBase) + SharedDLGFull._pretrain_level1',
                    'level1_encoder (pretrained 20 epochs, MSE to x via Linear decoder, then frozen; weights discarded)': gcn_info(l1_enc),
                    'level1_decoder': {'class': 'Linear', 'in': 64, 'out': Fref},
                    'encoder (input [x | level1 embedding])': gcn_info(aug.encoder), 'attr_decoder (target: original x)': gcn_info(aug.attr_decoder),
                    'struct_decoder': 'no GNN layer: inner product of z',
                    'params_main_at_reference_F': params(aug), 'params_level1_pretraining_at_reference_F': params(l1_enc) + params(l1_dec)},
        'shared': {'loss_and_score': 'per node: 0.5*||x_i - x_hat_i||_2 + 0.5*||A_i - (z_s z_s^T)_i||_2 (Euclidean norms, not squared); '
                                     'exact Gram evaluation without the N x N matrix (exact_sparse)',
                   'hid_dim': 64, 'num_layers': 4, 'dropout': 0.0, 'act': 'relu', 'lr_default': 0.004, 'epochs_used': 50,
                   'weight': 0.5, 'sigmoid_s': False},
        'receptive_field_hops': receptive(dom, base, aug, l1_enc),
        'docstring_vs_code': {
            'dlg_base.py module docstring': 'says "GCN over k-hop ego-net subgraphs" for the local encoder; the code runs both encoders on the same full-graph edge_index',
            'dlg.py class docstring': 'says the local encoder works "within k-hop ego-nets"; same mismatch',
            'dlg_base.py / dlg_full_base.py score formula': 'docstrings write squared norms; loss_func uses torch.linalg.vector_norm(ord=2) (not squared)',
            'dlg_full_base.py comment': 'states "DLGBase runs local_encoder + global_encoder on the SAME graph -> essentially a deeper GCN" (consistent with code)',
            'status': 'docstrings corrected in A31-D4 (behaviour identical: results/a31/architecture/d4_docstring_only_check.json)'},
        'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in sorted(SRC.glob('*.py'))
                          if p.name in ('dlg.py', 'dlg_base.py', 'dlg_full.py', 'dlg_full_base.py', 'shared_reconstruction.py',
                                        'stable_reconstruction.py', 'sparse_message.py', 'exact_reconstruction.py')},
        'pygod_dominant_source_sha256': sha(inspect.getsourcefile(pygod_dominant)),
        'detector_defaults': {
            'DLG': {k: (v.default if v.default is not inspect.Parameter.empty else None)
                    for k, v in inspect.signature(dlg_mod.DLG.__init__).parameters.items() if k in ('hid_dim', 'num_layers', 'alpha', 'lr', 'epoch', 'weight', 'dropout')},
            'DLGFull': {k: (v.default if v.default is not inspect.Parameter.empty else None)
                        for k, v in inspect.signature(dlg_full_mod.DLGFull.__init__).parameters.items() if k in ('hid_dim', 'num_layers', 'l1_hops', 'l1_epochs', 'l1_hid_dim', 'lr', 'epoch', 'weight')},
        },
    }
    (OUT / 'architecture_manifest.json').write_text(json.dumps(manifest, indent=1, default=str) + '\n')

    rows = []
    for g, F in sorted(dims.items()):
        d, b, a, le, ld = build(F)
        rows.append({'graph': g, 'F': F, 'DOMINANT': params(d), 'DLG-Base': params(b), 'DLG-Aug_main': params(a),
                     'DLG-Aug_level1_pretraining': params(le) + params(ld),
                     'DLG-Base_over_DOMINANT': round(params(b) / params(d), 3), 'DLG-Aug_main_over_DOMINANT': round(params(a) / params(d), 3)})
    with (OUT / 'params_by_graph.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    D, B, A = manifest['DOMINANT'], manifest['DLG-Base'], manifest['DLG-Aug']
    rf = manifest['receptive_field_hops']
    ratios = [r['DLG-Base_over_DOMINANT'] for r in rows]
    md = f"""# DOMINANT vs DLG-Base vs DLG-Aug (A31-D1, read from instantiated networks)

Backbone: SparseFusedGCN (= torch_geometric GCN), hid_dim 64, num_layers 4, dropout 0, ReLU, sigmoid_s False, weight 0.5, 50 epochs.

| Component | DOMINANT | DLG-Base | DLG-Aug |
|---|---|---|---|
| Encoder GCN layers | {D['shared_encoder']['layers']} | {B['local_encoder']['layers']} (local) + {B['global_encoder']['layers']} (global) = {B['local_encoder']['layers'] + B['global_encoder']['layers']}, same edges | {A['encoder (input [x | level1 embedding])']['layers']} on [x, level-1 embedding] |
| Activation between encoder blocks | n/a | none (PyG GCN has no activation after its last layer), so not a plain 4-layer GCN | n/a |
| Level-1 pretraining | none | none | GCN {A['level1_encoder (pretrained 20 epochs, MSE to x via Linear decoder, then frozen; weights discarded)']['layers']} layers + Linear, 20 epochs, frozen output appended to x |
| Fusion | none | z = s z_local + (1-s) z_global, s = sigmoid(alpha), alpha learned, init s = {B['sigmoid_alpha_init']} | none |
| Attribute decoder GCN layers | {D['attr_decoder']['layers']} | {B['attr_decoder']['layers']} | {A['attr_decoder (target: original x)']['layers']} |
| Structure decoder | {D['struct_decoder_gnn_before_inner_product']['layers']} GCN layer, then inner product | inner product of z (no GCN) | inner product of z (no GCN) |
| Hops behind structure latent | {rf['DOMINANT']['structure_latent (inner-product input)']} | {rf['DLG-Base']['structure_latent (inner-product input)']} | {rf['DLG-Aug']['structure_latent (inner-product input)']} |
| Hops behind attribute reconstruction | {rf['DOMINANT']['attribute_reconstruction']} | {rf['DLG-Base']['attribute_reconstruction']} | {rf['DLG-Aug']['attribute_reconstruction']} |
| Trainable parameters (F = {Fref}) | {D['params_at_reference_F']:,} | {B['params_at_reference_F']:,} | {A['params_main_at_reference_F']:,} (+{A['params_level1_pretraining_at_reference_F']:,} pretraining, discarded) |
| Loss and score | 0.5 L2 attribute error + 0.5 L2 structure error, exact Gram evaluation | same | same, attribute target = original x |

DLG-Base / DOMINANT parameter ratio over the {len(rows)} graphs: {min(ratios):.3f}--{max(ratios):.3f} (see params_by_graph.csv);
the absolute difference is the same on every graph: {sorted(set(r['DLG-Base'] - r['DOMINANT'] for r in rows))} parameters
(two extra 64x64 GCN layers, minus DOMINANT's structure-decoder GCN layer, plus alpha). DLG-Aug's main network has
{sorted(set(r['DOMINANT'] - r['DLG-Aug_main'] for r in rows))} fewer parameters than DOMINANT.

Consequences for the manuscript: DLG-Base differs from DOMINANT in encoder depth (4 vs 2 GCN layers), in the learned
shallow/deep fusion, in the structure decoder (no GCN layer before the inner product) and in parameter count, all at once.
Its "local" and "global" encoders run on the same graph, so the decoupling here is a learned mix of a shallow and a deep
representation, not the subgraph / meta-graph split of the earlier supervised DLG-GNN.
"""
    (OUT / 'dlg_vs_dominant.md').write_text(md)
    print(md)
    print('graphs:', len(rows), {r['graph']: r['F'] for r in rows})


if __name__ == '__main__':
    main()
