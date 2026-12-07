"""A31-D3 ladder variants: each variant differs from its neighbour only by the declared switch.

1. mix=None reproduces ExactDLGBase (V5) exactly: same weights from the same seed, same outputs.
2. V2 (mix 0, no structure GCN) equals DLG-Base with sigmoid(alpha) = 0 (the dropped V3) and has no alpha parameter.
3. V1 adds exactly DOMINANT's structure GCN (1 layer for num_layers 4) on top of V2; the attribute path is unchanged.
4. V4 uses a fixed 0.5 mix: z = 0.5 z_local + 0.5 z_global, no trainable alpha, one parameter fewer than DLG-Base.
5. V1p (junction ReLU) has the encoder of a plain 4-layer GCN.
6. The detector wrapper trains like SharedDLGBase: with mix=None, two CPU fits from the same seed give identical
   scores and loss history to SharedDLGBase.
Run: CUDA_VISIBLE_DEVICES= /mnt/d/_Work/goat_bank/.venv_cuda/bin/python -m pytest tests/benchmark/a31 -q -p no:cacheprovider
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))

from torch_geometric.data import Data  # noqa: E402
from torch_geometric.nn import GCN  # noqa: E402
from torch_geometric.utils import to_undirected  # noqa: E402

from gog_fraud.models.pygod.ladder_variants import LADDER, LadderDLGBase, SharedLadderDLG  # noqa: E402
from gog_fraud.models.pygod.shared_reconstruction import ExactDLGBase, SharedDLGBase  # noqa: E402

N, F, H = 40, 12, 16
RELU = torch.nn.functional.relu


@pytest.fixture()
def graph():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(N, F, generator=g, dtype=torch.float64)
    ei = torch.randint(0, N, (2, 160), generator=g)
    ei = to_undirected(ei[:, ei[0] != ei[1]], num_nodes=N)
    return x, ei


def dlg():
    torch.manual_seed(1)
    return ExactDLGBase(in_dim=F, hid_dim=H, num_layers=4, act=RELU, alpha=0.5, backbone=GCN).double()


def ladder(**switches):
    torch.manual_seed(1)
    return LadderDLGBase(in_dim=F, hid_dim=H, num_layers=4, act=RELU, alpha=0.5, backbone=GCN, **switches).double()


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_learned_mix_reproduces_dlg_base(graph):
    x, ei = graph
    a, b = dlg(), ladder(mix=None)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    xa, za = a(x, ei)
    xb, zb = b(x, ei)
    assert torch.equal(xa, xb) and torch.equal(za, zb)
    assert b.fusion_weight() == pytest.approx(1 / (1 + math.exp(-0.5)))


def test_v2_equals_dlg_base_with_sigmoid_alpha_zero(graph):
    x, ei = graph
    ref = dlg()
    with torch.no_grad():
        ref.alpha.fill_(-1e4)  # sigmoid(alpha) == 0 exactly in float64
    v2 = ladder(**LADDER['V2'])
    assert not hasattr(v2, 'alpha') or 'alpha' not in dict(v2.named_parameters())
    assert all(torch.equal(p, dict(ref.named_parameters())[k]) for k, p in v2.named_parameters())
    x1, z1 = ref(x, ei)
    x2, z2 = v2(x, ei)
    assert torch.equal(x1, x2) and torch.equal(z1, z2)
    assert n_params(v2) == n_params(ref) - 1


def test_v1_adds_only_dominant_structure_gcn(graph):
    x, ei = graph
    v1, v2 = ladder(**LADDER['V1']), ladder(**LADDER['V2'])
    assert len(v1.struct_nn.convs) == math.ceil(4 / 2) - 1 == 1
    assert n_params(v1) - n_params(v2) == H * H + H  # one GCN layer hid -> hid (weight + bias)
    shared = {k: v for k, v in v1.state_dict().items() if not k.startswith('struct_nn.')}
    assert all(torch.equal(v, v2.state_dict()[k]) for k, v in shared.items())  # same seed, struct GCN built last
    x1, zs1 = v1(x, ei)
    x2, z2 = v2(x, ei)
    assert torch.equal(x1, x2)                                  # attribute path unchanged
    assert torch.allclose(zs1, v1.struct_nn(z2, ei), atol=0)   # structure latent = struct GCN(z_global)


def test_v4_fixed_half_mix(graph):
    x, ei = graph
    v4, ref = ladder(**LADDER['V4']), dlg()
    assert 'alpha' not in dict(v4.named_parameters()) and n_params(v4) == n_params(ref) - 1
    with torch.no_grad():
        zl = v4.local_encoder(x, ei)
        z = 0.5 * zl + 0.5 * v4.global_encoder(zl, ei)
        xh, zs = v4(x, ei)
    assert torch.allclose(zs, z, atol=1e-12) and torch.allclose(xh, v4.attr_decoder(z, ei), atol=1e-12)
    assert v4.fusion_weight() == 0.5


def test_v1p_encoder_is_plain_four_layer_gcn(graph):
    x, ei = graph
    v1p = ladder(**LADDER['V1p'])
    plain = GCN(in_channels=F, hidden_channels=H, num_layers=4, out_channels=H, act=RELU).double()
    plain.convs.load_state_dict(torch.nn.ModuleList(list(v1p.local_encoder.convs) + list(v1p.global_encoder.convs)).state_dict())
    with torch.no_grad():
        _, zs = v1p(x, ei)
        assert torch.allclose(zs, v1p.struct_nn(plain(x, ei), ei), atol=1e-12)


def _fit(cls, data, **kw):
    torch.manual_seed(7)
    det = cls(epoch=3, gpu=-1, batch_size=0, verbose=0, hid_dim=H, message_backend='pyg_coo_reference',
              reconstruction_backend='exact_sparse', gradient_checkpointing=False, backbone=GCN, **kw)
    det.fit(data)
    return det, det.decision_function(data)


def test_wrapper_trains_like_shared_dlg_base(graph):
    x, ei = graph
    data = Data(x=x.float(), edge_index=ei, num_nodes=N)
    a, sa = _fit(SharedDLGBase, data)
    b, sb = _fit(SharedLadderDLG, data, mix=None)
    assert a.loss_history_ == b.loss_history_ and torch.equal(sa, sb)
    for name, sw in LADDER.items():
        d, s = _fit(SharedLadderDLG, data, **sw)
        assert torch.isfinite(s).all() and len(d.loss_history_) == 3, name
