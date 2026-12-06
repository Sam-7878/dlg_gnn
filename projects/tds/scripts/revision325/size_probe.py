"""R325 P1-1 size diagnostics (no training). Follows results/325/protocol_freeze_325.json.

D1  class x split graph-size statistics from results/319/cutoff_admissible_counts.csv
D2  ridge probe: does the pooled [mean || max] embedding of the mean-max GIN encode log1p(|V|)?
D3  logistic probe: do the same embeddings rank labels on train, validation and test?

A gate first re-scores every checkpoint on its test split; per-contract probabilities must match the stored
test.csv within 1e-5 (protocol_amendment_325a.json; attempts 1-2 used an AP/ROC-AUC gate, see probe_gate_attempt1.json).
Usage: python scripts/revision325/size_probe.py [--device cuda:1]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_max_pool, global_mean_pool

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
OUT = PROJECT / 'results/325'
sys.path.insert(0, str(PROJECT / 'scripts/revision314'))
from historical_gin import CausalLocalGIN  # noqa: E402

SEEDS = (7, 17, 27, 37, 47)
SPLITS = ('train', 'validation', 'test')
COUNTS = ('retained_nodes', 'retained_edges', 'full_history_nodes', 'full_history_edges')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_freeze():
    freeze = json.loads((OUT / 'protocol_freeze_325.json').read_text())
    for rel, h in freeze['inputs_sha256'].items():
        assert sha(PROJECT / rel) == h, f'input changed since freeze: {rel}'
    return freeze


def populations():
    counts = pd.read_csv(PROJECT / 'results/319/cutoff_admissible_counts.csv')
    out = {}
    for cohort, name in (('original', 'original_population.csv'), ('horizon7', 'horizon7_population.csv')):
        pop = pd.read_csv(PROJECT / 'results/317' / name)
        m = pop.merge(counts[counts.cohort == cohort].drop(columns=['label', 'chain']), on='sample_id', how='left', validate='1:1')
        assert len(m) == len(pop) and m.retained_nodes.notna().all()
        out[cohort] = m
    return out


def d1(pops):
    rows = []
    for cohort, frame in pops.items():
        for split in SPLITS:
            s = frame[frame.split == split]
            for label in (1, 0):
                c = s[s.label == label]
                row = dict(cohort=cohort, split=split, cls='positive' if label else 'other', n=len(c),
                           cap_reached=float((c.retained_edges >= 128).mean()))
                for col in COUNTS:
                    q = c[col].quantile([.25, .5, .75])
                    row.update({f'{col}_median': q[.5], f'{col}_q1': q[.25], f'{col}_q3': q[.75]})
                rows.append(row)
            # direction of each count as a raw score for the positive class (no fitting)
            auc ={col: float(roc_auc_score(s.label, np.log1p(s[col]))) for col in COUNTS}
            for r in rows[-2:]:
                r.update({f'{col}_auc_positive_larger': auc[col] for col in COUNTS})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'size_by_class_split.csv', index=False)
    return df


def load_graphs(cohort, frame):
    if cohort == 'original':
        packed = torch.load(ROOT / 'archive/tds/data/gog_scimain_v1/graph.pt', map_location='cpu', weights_only=False)['graphs']
        graphs = [Data(x=g['x'], edge_index=g['edge_index'], y=torch.tensor(float(g['label'])), chain_id=torch.tensor(g['chain_index']))
                  for g in packed]
    else:
        graphs = torch.load(PROJECT / 'private/317/horizon7_graphs.pt', map_location='cpu', weights_only=False)['graphs']
    assert len(graphs) == len(frame)
    assert all(int(g.y) == int(y) and int(g.chain_id) == int(c) for g, y, c in zip(graphs, frame.label, frame.chain_index))
    assert all(g.num_nodes == n for g, n in zip(graphs, frame.retained_nodes)), 'retained_nodes differ from graph sizes'
    return graphs


def checkpoint(cohort, seed):
    if cohort == 'original':
        ck = torch.load(PROJECT / f'results/314_applsci/runs/gin_bce/seed{seed}/checkpoint.pt', map_location='cpu', weights_only=False)
        m = json.loads((PROJECT / f'results/314_applsci/runs/gin_bce/seed{seed}/metrics.json').read_text())
        return ck['model_state_dict'], m['auc_pr'], m['auc_roc']
    ck = torch.load(PROJECT / f'private/319/checkpoints/gin0/seed{seed}.pt', map_location='cpu', weights_only=False)
    m = json.loads((PROJECT / f'results/319/runs/horizon7/gin0/seed{seed}/metrics.json').read_text())
    return ck['state'], m['test']['ap'], m['test']['roc_auc']


def stored_test(cohort, seed):
    if cohort == 'original':
        return PROJECT / f'results/314_applsci/runs/gin_bce/seed{seed}/test.csv'
    return PROJECT / f'results/319/runs/horizon7/gin0/seed{seed}/test.csv'


@torch.no_grad()
def embed(model, graphs, device):
    model.eval()
    emb, logit = [], []
    for b in DataLoader(graphs, batch_size=128, shuffle=False):
        b = b.to(device)
        h = F.relu(model.conv1(b.x, b.edge_index))
        h = F.relu(model.conv2(h, b.edge_index))
        pooled = torch.cat((global_mean_pool(h, b.batch), global_max_pool(h, b.batch)), dim=1)
        chain = F.one_hot(b.chain_id.long(), num_classes=3).float()
        emb.append(pooled.cpu())
        logit.append(model.head(torch.cat((pooled, chain), dim=1)).squeeze(-1).cpu())
    return torch.cat(emb).numpy(), torch.sigmoid(torch.cat(logit)).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:1')
    args = parser.parse_args()
    check_freeze()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    pops = populations()
    d1(pops)
    gate, size_rows, label_rows = [], [], []
    for cohort, frame in pops.items():
        graphs = load_graphs(cohort, frame)
        mask = {s: (frame.split == s).to_numpy() for s in SPLITS}
        y = frame.label.to_numpy()
        targets = {'log1p_retained_nodes': np.log1p(frame.retained_nodes.to_numpy()),
                   'log1p_full_history_nodes': np.log1p(frame.full_history_nodes.to_numpy())}
        for seed in SEEDS:
            state, ap_ref, roc_ref = checkpoint(cohort, seed)
            model = CausalLocalGIN(input_dim=3).to(device)
            model.load_state_dict(state)
            emb, prob = embed(model, graphs, device)
            ap = average_precision_score(y[mask['test']], prob[mask['test']])
            roc = roc_auc_score(y[mask['test']], prob[mask['test']])
            ref = pd.read_csv(stored_test(cohort, seed))
            assert (ref.label.to_numpy() == y[mask['test']]).all()
            dp = float(np.abs(prob[mask['test']] - ref.p_mean.to_numpy()).max())
            ok = dp <= 1e-5  # amended gate (protocol_amendment_325a.json)
            gate.append(dict(cohort=cohort, seed=seed, max_abs_dp=dp, ap=ap, ap_stored=ap_ref, roc_auc=roc, roc_auc_stored=roc_ref, pass_=ok))
            assert ok, gate[-1]
            sc = StandardScaler().fit(emb[mask['train']])
            z = sc.transform(emb)
            for name, t in targets.items():
                r = Ridge(alpha=1.0).fit(z[mask['train']], t[mask['train']])
                size_rows.append(dict(cohort=cohort, seed=seed, target=name,
                                      **{f'r2_{s}': float(r2_score(t[mask[s]], r.predict(z[mask[s]]))) for s in SPLITS}))
            lr = LogisticRegression(C=1, class_weight='balanced', max_iter=2000).fit(z[mask['train']], y[mask['train']])
            p = lr.predict_proba(z)[:, 1]
            row = dict(cohort=cohort, seed=seed)
            for s in SPLITS:
                row[f'probe_roc_{s}'] = float(roc_auc_score(y[mask[s]], p[mask[s]]))
                row[f'probe_ap_{s}'] = float(average_precision_score(y[mask[s]], p[mask[s]]))
                row[f'head_roc_{s}'] = float(roc_auc_score(y[mask[s]], prob[mask[s]]))
                row[f'head_ap_{s}'] = float(average_precision_score(y[mask[s]], prob[mask[s]]))
            label_rows.append(row)
            print(cohort, seed, 'gate ok', round(ap, 4), flush=True)
    (OUT / 'probe_gate.json').write_text(json.dumps(gate, indent=2) + '\n')
    pd.DataFrame(size_rows).to_csv(OUT / 'probe_size.csv', index=False)
    pd.DataFrame(label_rows).to_csv(OUT / 'probe_label.csv', index=False)
    print('P1-1 done')


if __name__ == '__main__':
    main()
