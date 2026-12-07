"""A31-D3 ladder-ablation variants between DOMINANT and DLG-Base (new module; the benchmark classes are unchanged).

Every variant is built from the DLG-Base modules and trained by the same detector class and loop as DLG-Base
(``SharedDLGBase`` -> ``SharedFullGraphMixin.fit``: Adam, full graph, exact Gram loss, same defaults), so the
only differences between ladder steps are the switches below.

    mix           None -> learned fusion sigmoid(alpha) (DLG-Base, initial alpha 0.5);
                  float m -> fixed weight on z_local: z = m * z_local + (1 - m) * z_global (alpha removed);
                  0.0 -> z = z_global exactly (deep representation only).
    struct_gcn    True -> a GCN with ceil(num_layers / 2) - 1 layers before the inner product, built exactly like
                  PyGOD DOMINANT's DotProductDecoder.nn (1 layer for num_layers = 4).
    junction_act  True -> apply the activation between the local and global encoder blocks
                  (the two 2-layer blocks then equal one plain 4-layer GCN).

Ladder (protocol A31_D3_PROTOCOL.yaml):
    V1  = mix 0.0, struct_gcn True   (DOMINANT with the DLG-Base 2+2 encoder; isolates depth)
    V2  = mix 0.0, struct_gcn False  (V1 without the structure GCN; equals DLG-Base with sigmoid(alpha) = 0)
    V4  = mix 0.5                    (DLG-Base with the fusion fixed at 0.5)
    V1p = mix 0.0, struct_gcn True, junction_act True (secondary: V1 with a ReLU at the junction)
V0 (DOMINANT), V5 (DLG-Base) and V6 (DLG-Aug) use the benchmark classes unchanged.
"""
from __future__ import annotations

import math

import torch

from .shared_reconstruction import ExactDLGBase, SharedDLGBase


class LadderDLGBase(ExactDLGBase):
    def __init__(self, in_dim, hid_dim=64, num_layers=4, dropout=0., act=torch.nn.functional.relu, alpha=0.5,
                 sigmoid_s=False, backbone=None, mix=None, struct_gcn=False, junction_act=False, **kwargs):
        super().__init__(in_dim=in_dim, hid_dim=hid_dim, num_layers=num_layers, dropout=dropout, act=act,
                         alpha=alpha, sigmoid_s=sigmoid_s, backbone=backbone, **kwargs)
        self.mix = None if mix is None else float(mix)
        if self.mix is not None:
            if not 0.0 <= self.mix <= 1.0:
                raise ValueError('mix must lie in [0, 1]')
            del self.alpha  # fixed fusion: no trainable alpha
            self.register_buffer('fixed_mix', torch.tensor(self.mix))
        self.junction_act = act if junction_act else None
        self.struct_nn = None
        if struct_gcn:  # created after attr_decoder, as in PyGOD DOMINANTBase (encoder, attr decoder, struct decoder)
            self.struct_nn = backbone(in_channels=hid_dim, hidden_channels=hid_dim,
                                      num_layers=math.ceil(num_layers / 2) - 1, out_channels=hid_dim,
                                      dropout=dropout, act=act, **kwargs)

    def fusion_weight(self) -> float:
        """Weight on z_local actually used (learned sigmoid(alpha) or the fixed value)."""
        if self.mix is None:
            return float(torch.sigmoid(self.alpha.detach()))
        return self.mix

    def forward(self, x, edge_index):
        z_local = self.local_encoder(x, edge_index)
        h = self.junction_act(z_local) if self.junction_act is not None else z_local
        z_global = self.global_encoder(h, edge_index)
        if self.mix is None:
            a = torch.sigmoid(self.alpha)
            z = a * z_local + (1.0 - a) * z_global
        elif self.mix == 0.0:
            z = z_global
        else:
            m = self.fixed_mix.to(z_global.dtype)
            z = m * z_local + (1.0 - m) * z_global
        self.emb = z.detach()
        z_structure = self.struct_nn(z, edge_index) if self.struct_nn is not None else z
        return self.attr_decoder(z, edge_index), z_structure


class SharedLadderDLG(SharedDLGBase):
    """SharedDLGBase (same training loop and defaults) with the ladder switches of LadderDLGBase."""

    def __init__(self, *args, mix=None, struct_gcn=False, junction_act=False, **kwargs):
        self.ladder = {'mix': mix, 'struct_gcn': bool(struct_gcn), 'junction_act': bool(junction_act)}
        super().__init__(*args, **kwargs)

    def init_model(self, **kwargs):
        kwargs.pop('subgraph_batch_size', None)
        return LadderDLGBase(
            in_dim=self.in_dim, hid_dim=self.hid_dim, num_layers=self.num_layers,
            dropout=self.dropout, act=self.act, alpha=self.alpha,
            sigmoid_s=False, backbone=self.backbone, **self.ladder, **kwargs,
        ).to(self.device)


LADDER = {
    'V1': {'mix': 0.0, 'struct_gcn': True},
    'V2': {'mix': 0.0, 'struct_gcn': False},
    'V4': {'mix': 0.5},
    'V1p': {'mix': 0.0, 'struct_gcn': True, 'junction_act': True},
}
