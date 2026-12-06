# DOMINANT vs DLG-Base vs DLG-Aug (A31-D1, read from instantiated networks)

Backbone: SparseFusedGCN (= torch_geometric GCN), hid_dim 64, num_layers 4, dropout 0, ReLU, sigmoid_s False, weight 0.5, 50 epochs.

| Component | DOMINANT | DLG-Base | DLG-Aug |
|---|---|---|---|
| Encoder GCN layers | 2 | 2 (local) + 2 (global) = 4, same edges | 2 on [x, level-1 embedding] |
| Activation between encoder blocks | n/a | none (PyG GCN has no activation after its last layer), so not a plain 4-layer GCN | n/a |
| Level-1 pretraining | none | none | GCN 2 layers + Linear, 20 epochs, frozen output appended to x |
| Fusion | none | z = s z_local + (1-s) z_global, s = sigmoid(alpha), alpha learned, init s = 0.6225 | none |
| Attribute decoder GCN layers | 2 | 2 | 2 |
| Structure decoder | 1 GCN layer, then inner product | inner product of z (no GCN) | inner product of z (no GCN) |
| Hops behind structure latent | 3 | mix of 2 and 4 | up to 4 |
| Hops behind attribute reconstruction | 4 | mix of 4 and 6 | up to 6 |
| Trainable parameters (F = 1433) | 197,401 | 201,562 | 197,337 (+189,081 pretraining, discarded) |
| Loss and score | 0.5 L2 attribute error + 0.5 L2 structure error, exact Gram evaluation | same | same, attribute target = original x |

DLG-Base / DOMINANT parameter ratio over the 19 graphs: 1.008--1.306 (see params_by_graph.csv);
the absolute difference is the same on every graph: [4161] parameters
(two extra 64x64 GCN layers, minus DOMINANT's structure-decoder GCN layer, plus alpha). DLG-Aug's main network has
[64] fewer parameters than DOMINANT.

Consequences for the manuscript: DLG-Base differs from DOMINANT in encoder depth (4 vs 2 GCN layers), in the learned
shallow/deep fusion, in the structure decoder (no GCN layer before the inner product) and in parameter count, all at once.
Its "local" and "global" encoders run on the same graph, so the decoupling here is a learned mix of a shallow and a deep
representation, not the subgraph / meta-graph split of the earlier supervised DLG-GNN.
