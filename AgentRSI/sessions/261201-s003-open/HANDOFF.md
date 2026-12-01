# Session 261201-s003-open — Epoch 2

## State of play

`/app/submission` contains **protected_adaptive_previous**, the immutable **V9** nominee. The original `/app/incumbent` is unchanged. All estate labels are equally trusted. **No statistically qualified promotion or Palong noninferiority is established.**

Official 80 m lift A/P/S **.129066/.395063/.279837**, composite **.267988**, delta incumbent **+.026543**, coordinates **+.249738**. Fixed-OOF whole-block composite 95% delta **[+.006839,+.048552]**; A/P intervals cross zero, Serting's lower bound is barely positive. This interval omits refit and selection uncertainty.

Noisy V9 **.097898/.304123/.173314**, composite **.191778**, delta incumbent **+.013425**, coordinates **+.150476**. Estate deltas **+.025827/−.001302/+.015750**. Palong's small loss is below noise SD .005; this is not proof of noninferiority. V9 replaced V6 under a rule frozen before V9 (pre_final_comparison.json). Previous session's ~.1991 V remains a higher composite but had wider L uncertainty and a Palong loss; current nominee does not dominate it.

Completed final-nominee repeats: **5** assignments, mean composite delta **+0.026685**, wins **5**, losses **0**. Parent V6 wins all ten repeated assignments in every estate. Repeats reuse labels, not independent confirmation. Final 160 m buffer lift 0.030379/0.052516/0.101487, composite 0.061461; delta incumbent +0.003692. Far-field gains are very small.

Binary recall@25% **50.00/85.71/68.52%**, incumbent **45.31/84.13/68.52%**. AirHitam reaches half, not a strict majority. AirHitam U Spearman(score,−NDVI) **0.419725**; 132 trees below −2.5 SD average risk percentile **0.8638**, **94.70%** top quarter; all 98 below −3 SD are top quarter. Unknown outcomes remain unknown. All 4344 aligned scores are in final_unlabelled_ranking.parquet.

Final CLI selfcheck/CV pass; fresh one/four-CPU predictions agree (max tolerance 1e−9), target permutations align to floating precision, peak observed child RSS~0.313 GiB, slowest recorded fresh invocation~15.9s amid concurrent research. Exact verified V9 source matches submission. Pins: lightgbm==4.7.0, threadpoolctl==3.8.0. Required tables: triage_v12,dino_sar,gee_quality,temporal_optical. Scratch-only wrapper supplies OpenMP from base sklearn wheel.

Nine V queries used, **six remain**; no more planned. One T4 job completed and VM explicitly stopped (final broker stop:141.438 GPU wall seconds). Ten audited tables total **74.54 MiB**, all 7220 exact keys/no NaNs/nonfinite/duplicates/forbidden names/symlinks. New: monthly_s2,presto,thermal_stress.

## What I tried

All results below are official 80 m A/P/S lift; composite. See REPORT.md for full table, controls and citations. Strong L does not guarantee external transfer.

| idea | A/P/S; composite | verdict | evidence path |
| --- | --- | --- | --- |
| incumbent | 0.099725/0.385871/0.238740; 0.241445 | Acceptance baseline | report/summary.csv; report/results/incumbent__official__*.npz |
| previous | 0.122454/0.399729/0.347794; 0.289992 | Previous adaptive nominee | report/summary.csv; report/results/previous__official__*.npz |
| bounded_hybrid | 0.124091/0.424723/0.283134; 0.277316 | L gain; Palong V loss | report/summary.csv; report/results/bounded_hybrid__official__*.npz |
| protected_coherence | 0.121391/0.396360/0.271690; 0.263147 | V6 balanced parent | report/summary.csv; report/results/protected_coherence__official__*.npz |
| protected_adaptive_previous | 0.129066/0.395063/0.279837; 0.267988 | Final V9 nominee; noninferiority unproven | report/summary.csv; report/results/protected_adaptive_previous__official__*.npz |
| selected_pigment | 0.121194/0.391316/0.385834; 0.299448 | Strong L; Palong V−.0397, reject | report/summary.csv; report/results/selected_pigment__official__*.npz |
| ordered_depth3 | 0.113205/0.447547/0.291011; 0.283921 | Strong L; Palong V−.0176, reject | report/summary.csv; report/results/ordered_depth3__official__*.npz |
| pretrained_all_ridge | 0.128070/0.386829/0.261498; 0.258799 | Small L, nearly flat V | report/summary.csv; report/results/pretrained_all_ridge__official__*.npz |
| thermal_0.15 | 0.099152/0.356816/0.240536; 0.232168 | No balanced gain | report/summary.csv; report/results/thermal_0.15__official__*.npz |
| matched_temporal | 0.112708/0.391577/0.251373; 0.251886 | No balanced gain | report/summary.csv; report/results/matched_temporal__official__*.npz |
| transport_hybrid | 0.110187/0.418999/0.276066; 0.268417 | Below stronger alternatives | report/summary.csv; report/results/transport_hybrid__official__*.npz |
| random_intercept | 0.092578/0.366370/0.225177; 0.228042 | Below incumbent | report/summary.csv; report/results/random_intercept__official__*.npz |

Mechanisms also covered robust/persistent/pigment trajectories, cross-fitted residual logistic loss, block bagging/source bagging, stand-conditioned transfer, OOF branch scaling, risk-controlled stacking, red-edge biochemical shapes, label-free moment transport, block-jackknife coefficients, spatial random effects, and frozen Presto with random controls. Native SAR/Yamaguchi/window experiments were not repeated without a new mechanism. All source/temporal/profile choices use L; no per-estate V coordinate ascent.

Final model is one common family: original ridge anchor plus a bounded selected ridge/shallow-LightGBM hybrid. Original inner3-fold profiles are selected with a .005 alternative penalty. Full-L choices: AirHitam source_regularized(C .3,source 4,clip 3); Palong capacity(200 trees,lambda 40); Serting low_context(C .15,context .5,clip 3). For original anchor top-decile training enrichment E, w=1/max(1,E/3); cap selected-hybrid deviation with w*SD(anchor)*tanh(delta/SD(anchor)). In-sample E can be wrongly confident; outer CV evaluates this rule honestly. Source-normalization and clipped transforms are training-only. Historical median canopy < 2 m gates the same compact low-canopy template set; historical height is not current age.

V1 bounded.187022(P−.017676), V2 Presto.180656(A−.004892), V3 conditioned.184973(P−.011258), V4 bag.184611(P−.022842), V5 ordered.184252(P−.017554), V6 confidence.187661(P−.003448), V7 pigment.179730(P−.039734), V8 locked no-temporal.186282(P−.006755), V9 final.191778(P−.001302). Locked V6−V8 is A−.003598/P+.003307/S+.004431, composite+.001380: too small for firm temporal conclusions. Source snapshots and score JSONs are immutable.

## Dead ends

- Fixed nonlinear capacity, ordered boosting, block bagging and stand conditioning repeatedly win L but lose Palong V. Do not blame equally trusted labels or mistake repeated L for new validation.
- The nested pigment representation's high Serting L gain does not transfer; do not carry its .299448 L composite as a verified improvement. Stable bounded profiles select reference for all full-L estates, so full-data predictions duplicate V1; do not spend a cosmetic repeat query.
- Frozen Presto full 24-month representations add modest L signal; recent/change and random controls are weak, V nearly flat. Raw monthly temporal summaries and biochemical indices are not a new strong disease signal.
- Landsat ST is entirely unavailable in Palong (2664 trees). Covariate-only zero/median imputation provides no thermal information. This is not evidence that canopy temperature is biologically irrelevant.
- Within-block matched directions, random intercepts, shrinkage, transport and block-risk selection do not solve transfer. Random-effect centre approximation is exploratory, not an exact hierarchical posterior.
- Initial offset cache omitted a source-dependency key. Invalid outputs were moved to report/invalid_cache_offset and excluded; corrected cached OOF arrays supply all tables. Initial quadrant splitter cut blocks and tripped its assertion before a full result; corrected quadrants assign block centroids. No invalid headline remains.
- Inherited triage_v12 lacks full raw compact/canopy provenance. Offline inference/refitting is self-contained, complete raw rebuild unproved. Encoder source/weights/hashes and remote versions are retained; future upstream/hardware changes may change floats. Presto extraction driver checks both code and weights hashes.

## Open leads, ranked

1. Prospective whole-block inspection and management/replanting history. Palong's L-to-V mismatch and61 labelled blocks dominate uncertainty; more adaptive V searches cannot resolve it.
2. Independently validate the frozen confidence-bound/profile combination. Check Palong noninferiority, top-quarter operational budgets, and distant blocks with adequate positives. Keep common model family and predeclare thresholds.
3. Improve AirHitam majority capture using new independent crown-resolved evidence. Current 50% recall at25% inspection remains insufficient; threshold tuning is not a ranking improvement.
4. Better present stand-age/canopy/soil covariates or finer contemporaneous imagery. Historical canopy proxy and coarse monthly reflectance are confounded by management.
5. Restore missing inherited raw provenance; prepare prospective acquisition windows before forecasting claims.

## How to resume

Read REPORT.md,selection.json,pre_final_comparison.json,verifier_summary.csv,summary.csv,repeated_summary.csv,block_bootstrap.csv,bootstrap_method.json and final checks. Preserve V9 unless a distinct mechanism meets balanced criteria. No active GPU; six V queries remain in this session. Candidate packages contain source, not fitted labels/scores. Do not re-query full-L identical statistical predictions with cosmetic source changes.

```bash
agentrsi selfcheck --submission /app/submission
agentrsi cv --submission /app/submission
OPENBLAS_NUM_THREADS=1 python /app/research/summarize.py
OPENBLAS_NUM_THREADS=1 python /app/research/variance_report.py
OPENBLAS_NUM_THREADS=1 python /app/research/audit.py
```

research/reproduce.sh lists experiments and preparation. common.evaluate uses valid OOF caches; force=True explicitly refits. Original-block repeat seeds 301–310(parent) and301–305(final where completed); bootstrap 26120103. Model transforms refit on training folds. GEE extraction requires authorized secret mount but inference is fully offline. Datasets remain only tables/manifests/extraction scripts. Preparation objects, GPU weights, plots and logs stay under report. New monthly extraction→frozen Presto GPU→copy table; always stop VM. Both code and pretrained weights have frozen hashes.

## Artifact index

- submission/: exact V9 pipeline.py,worker.py,adaptive_protection.py,prior_worker.py,model_engine.py,models.py,selection.py and pinned requirements. candidates/: immutable alternate packages.
- report/REPORT.md,HANDOFF.md,selection.json,pre_final_comparison.json: decision, safeguards and limitations.
- report/experiments.csv,summary.csv,repeated_summary.csv,block_bootstrap.csv,bootstrap_method.json; results/: OOF score/fold/original-group arrays. *_bootstrap.log preserve earlier controls.
- report/v01…v09*.json,verifier_summary.csv,verifier_final_budget.json: V evidence. report/verified_source_equivalence.json,final_source_hashes.json: verified package identity.
- report/feature_signs.csv,cross_estate_signs.csv,conditional_weights.csv,regimes.csv,confidence_weights.json,adaptive_full_profiles.json,error_rank_changes.csv,labelled_error_map.parquet,fold_analysis.csv: diagnostic evidence.
- report/inspection_budgets.csv,final_tails.csv,final_unlabelled_ranking.parquet,figures/: screening outputs and PNG/PDF figures.
- report/final_selfcheck.txt,final_cv.txt,fresh_runtime_contract.json,import_audit.json,dataset_audit.json,preparation_versions.json: contract, resource and hygiene evidence.
- datasets/monthly_s2,presto,thermal_stress: new per-tree assets and reproducible extraction code; seven retained inherited tables. report/provenance/: shards,model source/weights/hash/version records. report/literature/: retrieved primary pages and access statuses.
- research/: experiment scripts, packager, reproducibility/audit/report tools, reproduce.sh. No training labels/risk scores stored in datasets.
