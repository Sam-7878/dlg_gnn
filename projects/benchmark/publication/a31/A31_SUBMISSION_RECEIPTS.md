# A31 receipts

Record each step when it happens, with the date and the source. Do not fill a row in advance.

| Step | Record |
|---|---|
| SI deadline extension to 2027-06-20: Editorial Office e-mail (date, sender) or a capture of the Special Issue page | Recorded 2026-12-07. The author printed the Special Issue page (www.mdpi.com/si/242086) to `projects/benchmark/papers/journal/Applied Sciences_Special Issue_Machine Learning and Its Application for Anomaly Detection.pdf` (7 pages; PDF CreationDate 2026-12-05 17:57:16 KST; sha256 `7cab63ebe2261bf12fff2f952eee5b5f525edc9662330ef4ed3947542c291167`). Page text: "Deadline for manuscript submissions: 20 June 2027". Earlier searches (before 2026-12-05) had shown "31 December 2026"; on 2026-12-06 the page could not be read automatically (HTTP 403) |
| Professor, first check of `docs/work_reports/benchmark/256_A31_prof_review/A31_STORYLINE.md` (direction, title, D3 variants and graphs) | Recorded 2026-12-07 (author decisions, sent by the author after reading the storyline): (1) direction A (DLG-GNN validation paper): agreed; (2) title #2 "Unsupervised DLG-GNN for Graph Anomaly Detection: Exact Memory-Saving Training, Component Analysis and Cross-Domain Evaluation"; (3) D3 variants V0, V1, V2, V4, V5, V6 run; V3 replaced by the equivalence test; V7 dropped (capacity difference negligible); V1′ optional; preregistration OK; (4) D3 graphs: the default 18 (13 primary + 5 real-label); (5) design rationale accepted: GCN instead of GATv2 "to avoid the memory cost of edge attention and to control the comparison by using the same backbone as DOMINANT" |
| D3 preregistration frozen (protocol hash) | Recorded 2026-12-07 01:42:14 UTC: `results/a31/ablation/preregistration/A31_D3_PROTOCOL.yaml` sha256 `9b8a5ec4696dda19a6d2ed73b7aa73d66bc02749331d5384b2856b37285d87f8`; binding file lists git HEAD fd41224 and the sha256 of 10 executing files. Before the freeze: 10/10 tests in tests/benchmark/a31 passed; label-free synthetic smoke test (the first smoke attempt reused one data object, so DLG-Aug's in-place feature augmentation leaked into V1p; kept as `attempt1_smoke_synthetic_shared_data_object.json`; benchmark runs build a fresh graph per run). V1-prime included as a secondary contrast. Drive started 2026-12-07 10:42 KST |
| Professor, second check (RQ3 wording and abstract conclusion after D3) | Pending |
| Professor review of the restructured manuscript (English and Korean) | Pending |
| A30 forms marked "superseded by A31" | Pending (at the A31 freeze) |
| Freeze, two-author sign-off, evidence tag `benchmark-a31-evidence-YYYY-MM-DD-r1`, anonymous access checks | Pending |
| Editorial Office pre-submission inquiry (can also confirm the extension) | Pending |
| Similarity check against the earlier DLG-GNN preprint (10.20944/preprints202609.0848.v1), especially §3.1 | Pending |
| Preprints.org posting (URL, DOI, version) and SuSy submission (manuscript ID) | Pending |
