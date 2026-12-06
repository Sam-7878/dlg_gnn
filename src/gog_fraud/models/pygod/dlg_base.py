"""
DLGBase - Core Neural Network Module for the DLG (Decoupled Local-to-Global) Detector

Architecture (as implemented; docstring corrected in A31-D4, behaviour unchanged):
  1. Local Encoder: GCN with num_layers // 2 layers on the full graph (same edge_index as the global encoder),
     i.e. a shallow representation z_local. It does NOT operate on k-hop ego-net subgraphs.
  2. Global Encoder: GCN with the remaining layers on the SAME graph, applied to z_local (no activation in
     between, because PyG's GCN applies none after its last layer), i.e. a deeper representation z_global.
  3. Fusion: z = sigmoid(alpha) * z_local + (1 - sigmoid(alpha)) * z_global with a learned scalar alpha
     (initial alpha = 0.5, so the initial mix is sigmoid(0.5) ~ 0.62 on z_local).
  4. Feature Decoder: GCN reconstructing the node attributes from z.
  5. Structure Decoder: inner product z z^T (no GNN layer before it, unlike PyGOD's DOMINANT).

Anomaly Score = weight * ||x - x_hat||_2 + (1 - weight) * ||s - s_hat||_2  (Euclidean norms, not squared;
per-node reconstruction error; `weight` is unrelated to the fusion parameter alpha)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCN
from torch_geometric.utils import to_dense_adj


class DotProductDecoder(nn.Module):
    """Reconstructs adjacency matrix via dot product of node embeddings."""
    
    def __init__(self, sigmoid: bool = False):
        super().__init__()
        self.sigmoid = sigmoid
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        s_ = torch.mm(z, z.t())
        if self.sigmoid:
            s_ = torch.sigmoid(s_)
        return s_


class DLGBase(nn.Module):
    """
    Decoupled Local-to-Global Graph Neural Network (Base Module)
    
    This module implements the unsupervised DLG network used in the benchmark:
    - a shallow GCN encoder (num_layers // 2 layers) giving z_local,
    - a further GCN encoder on the same graph applied to z_local, giving the
      deeper z_global (with the default 4 layers: 2-hop and 4-hop representations),
    - a learned fusion of the two, and reconstruction decoders for attributes
      (GCN) and structure (inner product).
    
    "Local" and "global" therefore mean shallow and deep representations of the
    same graph; the intended separation of local and global anomalies is a design
    motivation, not a property enforced by the code (A31-D4 docstring correction).
    
    Parameters
    ----------
    in_dim : int
        Input feature dimension.
    hid_dim : int
        Hidden dimension for both encoders. Default: ``64``.
    num_layers : int
        Total number of GCN layers (split between local and global). Default: ``4``.
    dropout : float
        Dropout rate. Default: ``0.``.
    act : callable
        Activation function. Default: ``torch.nn.functional.relu``.
    alpha : float
        Weight balancing local vs global embeddings in fusion. Default: ``0.5``.
    sigmoid_s : bool
        Whether to apply sigmoid to reconstructed structure. Default: ``False``.
    backbone : torch.nn.Module
        GNN backbone class. Default: ``GCN``.
    """
    
    def __init__(self,
                 in_dim: int,
                 hid_dim: int = 64,
                 num_layers: int = 4,
                 dropout: float = 0.,
                 act=torch.nn.functional.relu,
                 alpha: float = 0.5,
                 sigmoid_s: bool = False,
                 backbone=GCN,
                 **kwargs):
        super().__init__()
        
        assert num_layers >= 2, "num_layers must be >= 2"
        
        # Split layers between local and global encoders
        local_layers = max(1, num_layers // 2)
        global_layers = max(1, num_layers - local_layers)
        
        # Level 1: Local Encoder — captures neighborhood-level patterns
        self.local_encoder = backbone(
            in_channels=in_dim,
            hidden_channels=hid_dim,
            num_layers=local_layers,
            out_channels=hid_dim,
            dropout=dropout,
            act=act,
            **kwargs
        )
        
        # Level 2: Global Encoder — captures graph-wide relational patterns
        self.global_encoder = backbone(
            in_channels=hid_dim,
            hidden_channels=hid_dim,
            num_layers=global_layers,
            out_channels=hid_dim,
            dropout=dropout,
            act=act,
            **kwargs
        )
        
        # Fusion gate: learnable weight to balance local vs global
        self.alpha = nn.Parameter(torch.tensor(alpha))
        
        # Feature Decoder: reconstructs original node attributes
        decoder_layers = max(1, num_layers // 2)
        self.attr_decoder = backbone(
            in_channels=hid_dim,
            hidden_channels=hid_dim,
            num_layers=decoder_layers,
            out_channels=in_dim,
            dropout=dropout,
            act=act,
            **kwargs
        )
        
        # Structure Decoder: reconstructs adjacency via dot product
        self.struct_decoder = DotProductDecoder(sigmoid=sigmoid_s)
        
        self.emb = None
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        """
        Forward pass through the Decoupled Local-to-Global architecture.
        
        Parameters
        ----------
        x : torch.Tensor
            Node feature matrix [N, in_dim].
        edge_index : torch.Tensor
            Edge index [2, E].
            
        Returns
        -------
        x_ : torch.Tensor
            Reconstructed node features [N, in_dim].
        s_ : torch.Tensor
            Reconstructed adjacency matrix [N, N].
        """
        # Level 1: Local encoding
        z_local = self.local_encoder(x, edge_index)
        
        # Level 2: Global encoding (using local embeddings as input)
        z_global = self.global_encoder(z_local, edge_index)
        
        # Fusion: learnable combination of local and global embeddings
        alpha = torch.sigmoid(self.alpha)
        z_fused = alpha * z_local + (1 - alpha) * z_global
        
        # Save embedding for potential downstream use
        self.emb = z_fused.detach()
        
        # Decode: reconstruct features
        x_ = self.attr_decoder(z_fused, edge_index)
        
        # Decode: reconstruct structure
        s_ = self.struct_decoder(z_fused)
        
        return x_, s_
    
    @staticmethod
    def loss_func(x, x_, s, s_, weight=0.5):
        """
        Compute per-node anomaly score as weighted reconstruction error.
        
        Score = weight * ||x - x_hat||_2 + (1-weight) * ||s - s_hat||_2  (Euclidean norms, not squared)
        
        Parameters
        ----------
        x : torch.Tensor
            Original node features [N, D].
        x_ : torch.Tensor
            Reconstructed features [N, D].
        s : torch.Tensor
            Original adjacency [N, N'] (may be subsampled).
        s_ : torch.Tensor
            Reconstructed adjacency [N, N'].
        weight : float
            Balance between attribute and structure error.
            
        Returns
        -------
        score : torch.Tensor
            Per-node anomaly scores [N].
        """
        # Attribute reconstruction error
        attr_error = torch.linalg.vector_norm(x - x_, ord=2, dim=1)
        
        # Structure reconstruction error
        struct_error = torch.linalg.vector_norm(s - s_, ord=2, dim=1)
        
        score = weight * attr_error + (1 - weight) * struct_error
        return score

    @staticmethod
    def process_graph(data):
        """Compute dense adjacency matrix for structure reconstruction."""
        data.s = to_dense_adj(data.edge_index, max_num_nodes=data.num_nodes)[0]
