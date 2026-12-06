# A31-D2 execution provenance (DOMINANT, DLG-Base, DLG-Aug, AnomalyDAE)

Cells audited: 270 of the 455-run registry (the 4 reconstruction detectors).

| Campaign | Model | Reconstruction backend | Partition used | Approximation used | Evidence | Cells |
|---|---|---|---|---|---|---:|
| benchmark_a05_bitcoinotc_v1 | AnomalyDAE | chunked_exact | False | False | direct (run record) | 5 |
| benchmark_a05_bitcoinotc_v1 | DLG-Aug | exact_sparse | False | False | direct (run record) | 5 |
| benchmark_a05_bitcoinotc_v1 | DLG-Base | exact_sparse | False | False | direct (run record) | 5 |
| benchmark_a05_bitcoinotc_v1 | DOMINANT | exact_sparse | False | False | direct (run record) | 5 |
| benchmark_a08_crypto_clean_v1 | AnomalyDAE | chunked_exact | False | False | direct (resolved model config) | 15 |
| benchmark_a08_crypto_clean_v1 | DLG-Aug | exact_sparse | False | False | direct (resolved model config) | 15 |
| benchmark_a08_crypto_clean_v1 | DLG-Base | exact_sparse | False | False | direct (resolved model config) | 15 |
| benchmark_a08_crypto_clean_v1 | DOMINANT | exact_sparse | False | False | direct (resolved model config) | 15 |
| benchmark_lanl_redteam_v1 | AnomalyDAE | chunked_exact | False |  | indirect (run script bytecode; run JSON has no backend fields) | 5 |
| benchmark_lanl_redteam_v1 | DLG-Aug | exact_sparse | False |  | indirect (run script bytecode; run JSON has no backend fields) | 5 |
| benchmark_lanl_redteam_v1 | DLG-Base | exact_sparse | False |  | indirect (run script bytecode; run JSON has no backend fields) | 5 |
| benchmark_lanl_redteam_v1 | DOMINANT | exact_sparse | False |  | indirect (run script bytecode; run JSON has no backend fields) | 5 |
| benchmark_sci_round5_final | AnomalyDAE | chunked_exact | False | False | direct (run record) | 35 |
| benchmark_sci_round5_final | DLG-Aug | exact_sparse | False | False | direct (run record) | 45 |
| benchmark_sci_round5_final | DLG-Base | exact_sparse | False | False | direct (run record) | 45 |
| benchmark_sci_round5_final | DOMINANT | exact_sparse | False | False | direct (run record) | 45 |

**Cells from the dense partitioned path or with an approximation flag: 0.** Cells without an identified backend: 0.

The partitioned dense path in `scripts/benchmark_8x10_pipeline.py` produced none of the reported cells. All DOMINANT, DLG-Base and DLG-Aug cells used the exact full-graph Gram evaluation (`exact_sparse`), and all AnomalyDAE cells used the exact row-block evaluation (`chunked_exact`). For LANL-RedTeam (35 runs, 20 of them in this table) the evidence is indirect: the run JSONs carry no backend fields, and the surviving bytecode of the run script references `shared_reconstruction` (Shared* classes), `exact_sparse` and `chunked_exact` and no partitioning.

A29 extension studies build the same Shared* classes with `exact_sparse` / `chunked_exact` (`scripts/a29_models.make`).

## Code identity (a08 run manifests vs current tree)

| File | Hash at run time | Hash now | Status |
|---|---|---|---|
| `environment/locks/benchmark-a03-cuda.lock.txt` | `7e8ab65308d82833…` | `7e8ab65308d82833…` | same |
| `installed_pygod/detector/__init__.py` | `3679027a6cd364ed…` | `3679027a6cd364ed…` | same |
| `installed_pygod/detector/adone.py` | `fe3d6f9542952989…` | `fe3d6f9542952989…` | same |
| `installed_pygod/detector/anomalous.py` | `6713bd24196eda1d…` | `6713bd24196eda1d…` | same |
| `installed_pygod/detector/anomalydae.py` | `049f7b0cba348d21…` | `049f7b0cba348d21…` | same |
| `installed_pygod/detector/base.py` | `15f940d67202371b…` | `15f940d67202371b…` | same |
| `installed_pygod/detector/cola.py` | `e000d619e27b0b81…` | `e000d619e27b0b81…` | same |
| `installed_pygod/detector/conad.py` | `27fa6e0920d34c72…` | `27fa6e0920d34c72…` | same |
| `installed_pygod/detector/dmgd.py` | `fcc6c5ec354645c1…` | `fcc6c5ec354645c1…` | same |
| `installed_pygod/detector/dominant.py` | `a2cad916709f5919…` | `a2cad916709f5919…` | same |
| `installed_pygod/detector/done.py` | `2ca966c464bcfa3f…` | `2ca966c464bcfa3f…` | same |
| `installed_pygod/detector/gaan.py` | `b9823830b47961f6…` | `b9823830b47961f6…` | same |
| `installed_pygod/detector/gadnr.py` | `0fa3fd739676a56a…` | `0fa3fd739676a56a…` | same |
| `installed_pygod/detector/gae.py` | `23cdf7f31846bd46…` | `23cdf7f31846bd46…` | same |
| `installed_pygod/detector/guide.py` | `e2d207948282ffa1…` | `e2d207948282ffa1…` | same |
| `installed_pygod/detector/ocgnn.py` | `b6060bc764c29da3…` | `b6060bc764c29da3…` | same |
| `installed_pygod/detector/one.py` | `86a9ba24ee34f4e3…` | `86a9ba24ee34f4e3…` | same |
| `installed_pygod/detector/radar.py` | `bac68e93a091aa6e…` | `bac68e93a091aa6e…` | same |
| `installed_pygod/detector/scan.py` | `6ebc159b5f35dab4…` | `6ebc159b5f35dab4…` | same |
| `installed_pygod/nn/__init__.py` | `7a8142b648a923d0…` | `7a8142b648a923d0…` | same |
| `installed_pygod/nn/adone.py` | `2312bdb5f076a18a…` | `2312bdb5f076a18a…` | same |
| `installed_pygod/nn/anomalydae.py` | `3c9976eb34dc59df…` | `3c9976eb34dc59df…` | same |
| `installed_pygod/nn/cola.py` | `30a0bf0af9f45043…` | `30a0bf0af9f45043…` | same |
| `installed_pygod/nn/conv.py` | `e5dd4683098d9c19…` | `e5dd4683098d9c19…` | same |
| `installed_pygod/nn/decoder.py` | `84db04caaef4fc26…` | `84db04caaef4fc26…` | same |
| `installed_pygod/nn/dmgd.py` | `795c3f2e716b2947…` | `795c3f2e716b2947…` | same |
| `installed_pygod/nn/dominant.py` | `af3f2725243fec40…` | `af3f2725243fec40…` | same |
| `installed_pygod/nn/done.py` | `c86ca77807e3e358…` | `c86ca77807e3e358…` | same |
| `installed_pygod/nn/encoder.py` | `340cda6add1147f0…` | `340cda6add1147f0…` | same |
| `installed_pygod/nn/functional.py` | `5294db5d415953e2…` | `5294db5d415953e2…` | same |
| `installed_pygod/nn/gaan.py` | `5f2ca900bb48e223…` | `5f2ca900bb48e223…` | same |
| `installed_pygod/nn/gadnr.py` | `c070dd66d3de6b74…` | `c070dd66d3de6b74…` | same |
| `installed_pygod/nn/gae.py` | `8489beb3dbe92ca2…` | `8489beb3dbe92ca2…` | same |
| `installed_pygod/nn/guide.py` | `6ce5f90e4ade4b5d…` | `6ce5f90e4ade4b5d…` | same |
| `installed_pygod/nn/nn.py` | `a5463a9ac0ce8d5e…` | `a5463a9ac0ce8d5e…` | same |
| `installed_pygod/nn/ocgnn.py` | `eb8996d83cfbd9f8…` | `eb8996d83cfbd9f8…` | same |
| `installed_pygod/utils/__init__.py` | `4acf88afca9137d9…` | `4acf88afca9137d9…` | same |
| `installed_pygod/utils/score_converter.py` | `3d32b2357cfec961…` | `3d32b2357cfec961…` | same |
| `installed_pygod/utils/utility.py` | `7e0a4c7325362a55…` | `7e0a4c7325362a55…` | same |
| `src/gog_fraud/data/benchmark_lineage.py` | `9901d1dffa2b55bb…` | `9901d1dffa2b55bb…` | same |
| `src/gog_fraud/data/benchmark_metrics.py` | `2a1c5d368a2612f2…` | `2a1c5d368a2612f2…` | same |
| `src/gog_fraud/data/benchmark_node_adapter.py` | `a68d2f103bc09cce…` | `a68d2f103bc09cce…` | same |
| `src/gog_fraud/data/crypto_raw.py` | `3636af0b1a5cdfce…` | `3636af0b1a5cdfce…` | same |
| `src/gog_fraud/data/dgraphfin_aligned.py` | `19b26f7f56d0fd5e…` | `19b26f7f56d0fd5e…` | same |
| `src/gog_fraud/models/a08_gadnr_numerics.py` | `160fc3393271f7c1…` | `160fc3393271f7c1…` | same |
| `src/gog_fraud/models/pygod/__init__.py` | `666e7e6e58789570…` | `666e7e6e58789570…` | same |
| `src/gog_fraud/models/pygod/data_adapter.py` | `6cf20817145063b5…` | `6cf20817145063b5…` | same |
| `src/gog_fraud/models/pygod/dlg.py` | `a869ade9da1e8d52…` | `a869ade9da1e8d52…` | same |
| `src/gog_fraud/models/pygod/dlg_base.py` | `fdd964011b67cd1f…` | `fdd964011b67cd1f…` | same |
| `src/gog_fraud/models/pygod/dlg_full.py` | `1d862bf780ab83ba…` | `1d862bf780ab83ba…` | same |
| `src/gog_fraud/models/pygod/dlg_full_base.py` | `82c357d49ecff6ea…` | `82c357d49ecff6ea…` | same |
| `src/gog_fraud/models/pygod/exact_reconstruction.py` | `c490d2b1fb43d2ec…` | `c490d2b1fb43d2ec…` | same |
| `src/gog_fraud/models/pygod/gadnr.py` | `a4253d1530d7957c…` | `a4253d1530d7957c…` | same |
| `src/gog_fraud/models/pygod/shared_reconstruction.py` | `1919079c4e806a79…` | `1919079c4e806a79…` | same |
| `src/gog_fraud/models/pygod/sparse_message.py` | `5d4b00cbcc56ece5…` | `5d4b00cbcc56ece5…` | same |
| `src/gog_fraud/models/pygod/stable_reconstruction.py` | `713be1fdad8ad77c…` | `713be1fdad8ad77c…` | same |
| `src/gog_fraud/pipelines/benchmark_crypto.py` | `94a1fddae6bc36db…` | `94a1fddae6bc36db…` | same |

Manuscript statements checked against this record: "fitted on the full observable graph" (Protocol), "the memory-saving loss" for DOMINANT, DLG-Base and DLG-Aug (Section 3.3), "same objective" (Section 5.2): consistent.
