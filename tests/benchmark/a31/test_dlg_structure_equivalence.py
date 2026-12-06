"""A31-D4 equivalence tests for the unsupervised DLG networks (behaviour of the code used in the benchmark).

1. DLG-Base with sigmoid(alpha) = 0 is exactly a "deep DOMINANT": two 2-layer GCN blocks stacked without an activation at
   the junction, a 2-layer GCN attribute decoder and NO GCN layer before the inner product.
2. That stack is not a plain 4-layer GCN: PyG's GCN applies no activation after its last layer, so DLG-Base has no ReLU
   between its local and global encoder (layers 2 and 3).
3. The learned fusion starts at sigmoid(0.5) = 0.6225, not 0.5.
4. The exact (Gram) loss of ExactDLGBase equals the dense loss of DLGBase on a small graph.
Run: /mnt/d/_Work/goat_bank/.venv_cuda/bin/python -m pytest tests/benchmark/a31 -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

from torch_geometric.nn import GCN  # noqa: E402
from torch_geometric.utils import to_dense_adj, to_undirected  # noqa: E402

from gog_fraud.models.pygod.dlg_base import DLGBase  # noqa: E402
from gog_fraud.models.pygod.exact_reconstruction import exact_double_reconstruction_score  # noqa: E402
from gog_fraud.models.pygod.shared_reconstruction import ExactDLGBase  # noqa: E402

N, F, H = 40, 12, 16


@pytest.fixture()
def graph():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N, F, generator=g, dtype=torch.float64)
    ei = torch.randint(0, N, (2, 160), generator=g)
    ei = to_undirected(ei[:, ei[0] != ei[1]], num_nodes=N)
    return x, ei


def make_dlg(dtype=torch.float64):
    torch.manual_seed(1)
    return ExactDLGBase(in_dim=F, hid_dim=H, num_layers=4, dropout=0.0, act=torch.nn.functional.relu,
                        alpha=0.5, sigmoid_s=False, backbone=GCN).to(dtype)


class DeepDominantNoStructGCN(torch.nn.Module):
    """Reference: encoder = GCN block (2) -> GCN block (2) with no activation in between; attr decoder GCN (2); z for structure."""

    def __init__(self, dlg):
        super().__init__()
        self.enc1, self.enc2, self.attr = dlg.local_encoder, dlg.global_encoder, dlg.attr_decoder

    def forward(self, x, ei):
        z = self.enc2(self.enc1(x, ei), ei)
        return self.attr(z, ei), z


def score(x, x_hat, z, ei):
    return exact_double_reconstruction_score(x, x_hat, z, ei, weight=0.5, backend='exact_sparse')


def test_alpha_zero_equals_deep_dominant_without_structure_gcn(graph):
    x, ei = graph
    dlg = make_dlg()
    with torch.no_grad():
        dlg.alpha.fill_(-1e4)  # sigmoid(alpha) == 0 exactly in float64: z = z_global
    ref = DeepDominantNoStructGCN(make_dlg())  # same seed -> identical weights
    ref.load_state_dict({k: v for k, v in DeepDominantNoStructGCN(dlg).state_dict().items()})
    xh1, z1 = dlg(x, ei)
    xh2, z2 = ref(x, ei)
    assert torch.equal(z1, z2) and torch.equal(xh1, xh2)
    s1, s2 = score(x, xh1, z1, ei), score(x, xh2, z2, ei)
    assert torch.allclose(s1, s2, rtol=0, atol=1e-12)
    s1.mean().backward(); s2.mean().backward()
    for (n1, p1), (n2, p2) in zip(DeepDominantNoStructGCN(dlg).named_parameters(), ref.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, rtol=0, atol=1e-12), n1


def test_dlg_base_encoder_is_not_a_plain_four_layer_gcn(graph):
    x, ei = graph
    dlg = make_dlg()
    plain = GCN(in_channels=F, hidden_channels=H, num_layers=4, out_channels=H, act=torch.nn.functional.relu).to(torch.float64)
    convs = list(dlg.local_encoder.convs) + list(dlg.global_encoder.convs)
    plain.convs.load_state_dict(torch.nn.ModuleList(convs).state_dict())
    with torch.no_grad():
        two_blocks = dlg.global_encoder(dlg.local_encoder(x, ei), ei)
        four_layers = plain(x, ei)
        manual = dlg.global_encoder(torch.relu(dlg.local_encoder(x, ei)), ei)
    assert not torch.allclose(two_blocks, four_layers)   # DLG-Base: no ReLU between layer 2 and layer 3
    assert torch.allclose(manual, four_layers, atol=1e-12)  # adding that ReLU recovers the plain 4-layer GCN


def test_fusion_starts_at_sigmoid_half():
    dlg = make_dlg()
    assert float(dlg.alpha) == pytest.approx(0.5)
    assert float(torch.sigmoid(dlg.alpha)) == pytest.approx(0.6225, abs=1e-4)


def test_exact_loss_equals_dense_loss(graph):
    x, ei = graph
    exact = make_dlg()
    dense = DLGBase(in_dim=F, hid_dim=H, num_layers=4, dropout=0.0, act=torch.nn.functional.relu,
                    alpha=0.5, sigmoid_s=False, backbone=GCN).to(torch.float64)
    dense.load_state_dict(exact.state_dict())
    xh_e, z = exact(x, ei)
    xh_d, s_hat = dense(x, ei)
    s = to_dense_adj(ei, max_num_nodes=N)[0].to(torch.float64)
    assert torch.allclose(xh_e, xh_d, atol=1e-12)
    assert torch.allclose(score(x, xh_e, z, ei), DLGBase.loss_func(x, xh_d, s, s_hat, weight=0.5), atol=1e-9)
