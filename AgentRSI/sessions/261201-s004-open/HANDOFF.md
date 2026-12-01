# Session 261201-s004-open — Epoch 2

## State of play

`/app/submission` contains **oof_skill**, the exact immutable **V2** package. `/app/incumbent` is unchanged. All three estates' labels are equally trusted. Statistical promotion and Palong noninferiority remain unproved.

Official 80 m lift A/P/S: **.131309 / .388343 / .284558**; composite **.268070**, delta incumbent **+.026624**, coordinates **+.249819**. Fixed-OOF 5,000 whole-block composite delta 95% interval **[+.001881, +.051055]**; each estate interval crosses zero. This omits refit and selection uncertainty.

Noisy V2 A/P/S: **.102025 / .308019 / .188910**; composite **.1996515**, delta incumbent **+.0212982**, coordinates **+.1583497**. Estate point deltas **+.029954 / +.002594 / +.031347**. The difference from previous-session final .194809 is only +.004843 and is comparable to noise; superiority over that model is not established.

All **10** repeated whole-block assignments improve every estate over incumbent. Mean estate deltas **+.024509 / +.029802 / +.049027**; mean composite **+.034446**, range **+.026639 to +.047549**. Repeats reuse outcomes. At 160 m blocks composite .247628 (+.033420); regions .239975 (+.037827); 160 m buffer .064238 (+.006469), with AirHitam −.003967. Far-field weakness remains.

Binary recall@25% A/P/S **50.00 / 82.54 / 68.52%**. AirHitam does not reach a strict majority. Palong captures one fewer positive than incumbent at this budget despite a small AP gain. All 98 AirHitam U trees below −3 training NDVI SD remain in the top quarter; 94.70% of 132 below −2.5 SD do so. Spearman(score,−NDVI)=+.444943. Unknown U outcomes remain unknown.

Final CLI selfcheck and CV PASS. Fresh one/four-CPU predictions agree exactly; target permutations agree below 4e−16. Slowest observed call ~9.4 s, max child RSS ~.318 GiB. All 4,344 aligned U scores saved. **3 V queries used; 12 intentionally unused. No active GPU**; VM explicitly stopped after 353.342 GPU wall seconds. Nine tables total 43.80 MiB and pass audit. Runtime requires only triage_v12, dino_sar, gee_quality, temporal_optical.

The unified model is the inherited source-prior ridge anchor plus selected ridge/shallow-LightGBM hybrid. Inner original-block CV selects existing compact profiles with a .005 alternative penalty. Anchor confidence is estimated using three-fold original-block OOF AP lift. Shared weight `clip(1/(1+(AP_lift/.30)^4), .15, 1)` bounds hybrid deviation by `w * SD(anchor) * tanh(delta/SD(anchor))`. Full-L confidence A/P/S .044740/.414673/.179161 gives weights .999506/.215036/.887153. Original NDVI budgetfloor guard is retained.

## What I tried

Official 80 m A/P/S lift; composite. All transforms/profile choices/confidence estimates refit inside outer training blocks. Full experimental and paired tables: REPORT.md, summary.csv, paired_metrics.csv, results/.

| Idea | A/P/S; composite | Verdict | Evidence path |
| --- | --- | --- | --- |
| Incumbent | .099725/.385871/.238740; .241445 | Acceptance baseline | incumbent_cv.txt; results/incumbent* |
| Exact s003 rule | .129066/.395063/.279837; .267988 | Previous result reproduced | confidence_refreshed.log; results/s003* |
| OOF enrichment | .131127/.397911/.289189; .272742 | V1 .190804; nearly flat Palong | v01_oof_enrichment.json; oof_cli_cv.txt |
| OOF AP confidence | .131309/.388343/.284558; .268070 | Final V2 .199651; all point gains | v02_oof_skill.json; final_cv.txt; final_block_bootstrap.csv |
| Asymmetric tail protection | .131127/.416885/.284396; .277469 | V3 .193432 below V2 | v03_rank_asymmetric.json |
| Low-skill larger radius | .126027/.388774/.287677; .267493 | Bootstrap crosses zero, AirHitam buffer loss; no V | trust_geometry.log; geometry_bootstrap.log |
| Repeated/five-fold confidence and SE | ~.2676–.2695 composite | Tiny, inconsistent incremental gains; no V | robust_confidence.log; robust_bootstrap.log |
| Terrain/DynamicWorld compact offset | 0.073319/0.400432/0.235037; 0.236263 | AirHitam loss; reject | environment_models.log |
| Frozen Satlas MS features | See summary.csv | Unbalanced learned/raw controls; reject | satlas_models.log; satlas_ablations.log |
| Compact sign-consistent temporal direction | .127107/.398790/.292266; .272721 | No balanced gain over parent | compact_correction.log |
| Observation cloud reliability | .093816/.380021/.235915; .236584 | All-estate losses | observation_models.log |
| Low-canopy radius profile | .131309/.388343/.288197; .269283 | Only Serting changes vs checkpoint; no V | regime_radius.log; regime_bootstrap.log |
| Pure optical without coordinates | See summary.csv | Geographic-dependence control | pure_signal.log |

New label-free multispectral representation: official Satlas SwinT, nine channels, matched April–August 2025/2026 SR/TCI medians, 70 m patches, four-scale mean pooling and 48 PCs per date/change. No labels uploaded. New environment table uses projected Copernicus GLO30 terrain and 2023/2026 Dynamic World probabilities/change. Almost entirely missing 2020 observations were excluded. Both reusable tables are retained as negative-result assets.

## Dead ends

- Do not spend V queries on cosmetic confidence changes. Full-L AirHitam V1/V2 weights are nearly identical, yet noisy V differs ~.0072. Cached content-hash noise is material. No superiority over the previous session is established.
- Global radius relaxation and rank interpolation can raise L but fail balanced repeats or AirHitam buffers. Regime-only Serting gains do not meet two-estate improvement over the checkpoint. Repeated confidence SE variants add no compelling common gain.
- Satlas embeddings, raw-patch spectral/texture controls, optical-conditioned embeddings, terrain/land-cover residuals, compact sign-constrained offsets and observation-quality weights fail balanced incremental improvement. Do not repeat without a new mechanism.
- Native ALOS encoders, RVI, broad tabular and Presto sweeps were already closed in prior sessions and were not repeated. Historical canopy height is not current stand age. AirHitam conditional qNDVI has the opposite sign to its marginal association; forcing signs is not a cure for collinearity.
- GPU extraction succeeded initially, but a directory download was rejected, then an oversized archive exceeded 128 MB. A compact 3.6 MB archive recovered the original extraction without retraining. VM stopped; source, weights/input/PCA hashes and remote versions retained.
- Initial research s003 comparison used fractional enrichment; the original uses floor(.1n). The exact rule and cached result comparisons were corrected. No invalid headline remains. Cache keys include source-code dependencies and source-estate labels/covariates. Report tables regenerate from OOF arrays.
- Inherited triage_v12 still lacks complete older raw compact/canopy provenance. Offline inference/refitting is self-contained; a full raw rebuild is unproved. Satlas SR medians differ from L1C scene pretraining; resampling a 70 m chip to 112 pixels changes representation scale. These negative results do not rule out every foundation model.

## Open leads, ranked

1. Prospective whole-block inspection with management/replanting history. Near-zero Palong V delta and only nine Serting L blocks limit inference. More adaptive V queries cannot replace new outcomes.
2. Independently validate the frozen OOF AP rule with enough positives, inspection costs and predeclared Palong noninferiority criteria. Preserve current source before modifying it.
3. New crown-resolved independent evidence for AirHitam. Current 50% recall at 25% inspection remains insufficient; threshold tuning cannot improve ranking.
4. Restore inherited raw-feature provenance and define prospective acquisition windows. Historical height and land cover remain confounded by management.

## How to resume

Read REPORT.md, selection_preregistered.json, selection_final.json, summary.csv, final_block_bootstrap.csv, final_repeated_summary.csv, confidence_fold_diagnostics.csv, full_confidence.json and final checks. Exact V2 source is in candidates/oof_skill and /shared/s004_skill. No further V queries planned. Incumbent unchanged; GPU stopped. The research campaign stopped on observed diminishing returns after four-plus distinct directions.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AGENTRSI_CPUS=1 agentrsi selfcheck --submission /app/submission
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AGENTRSI_CPUS=1 agentrsi cv --submission /app/submission
OPENBLAS_NUM_THREADS=1 python /app/research/summarize.py
OPENBLAS_NUM_THREADS=1 python /app/research/fit_honesty.py
python /app/research/import_audit.py
```

research/reproduce.sh lists model experiments. Cached components live only under report; inference never reads report/data/rasters/prior, and uses ctx datasets/scratch. New GEE extraction requires the authorized secret mount but never archives credentials. Satlas rebuild: datasets/satlas/extract_chips.py → remote encode_gpu.py → consolidate.py; checkpoint hash is checked. Future GPU/source behavior may alter floats, so byte-identical neural rebuilding is not promised.

## Artifact index

- submission/: exact V2 pipeline.py, worker.py, confidence.py, model_engine.py, models.py, prior_worker.py, config.json, requirements.txt. Pins lightgbm==4.7.0 and threadpoolctl==3.8.0. Scratch wrapper resolves base sklearn OpenMP. candidates/: immutable alternate packages.
- report/REPORT.md, HANDOFF.md, selection*.json, research_conclusions.md: scientific decision, caveats and next steps.
- summary.csv, paired_metrics.csv, experiments.csv, final_repeated_summary.csv, final_block_bootstrap.csv, bootstrap_method.json; results/: OOF scores/folds/groups/labels/coordinates; components/: cached training ingredients, never inference inputs.
- v01/v02/v03*.json, final_source_hashes.json, verified_source_equivalence.json: noisy V evidence and exact package identity. Three queries used, twelve remaining.
- feature_marginals.csv, cross_estate_signs.csv, conditional_weights.csv, regimes.csv, confidence_fold_diagnostics.csv, full_confidence.json, full_robust_confidence.json, spatial_audit.csv, error_by_block.csv, labelled_error_ranks.parquet.
- inspection_budgets.csv, final_unlabelled_ranking.parquet, figures/inspection_curves.png/pdf and v_points.png/pdf: operational diagnostics and exportable plots.
- final_selfcheck.txt, final_cv.txt, fresh_runtime_contract.json, import_audit.json, dataset_audit.json, oof_skill_equivalence_tail.json: contract, CPU/order/tail/pins/hygiene evidence.
- datasets/environment and datasets/satlas: new exact-key tables/manifests/scripts. Seven inherited tables unchanged. report/provenance/: raw covariates/PCA/input hashes/metadata; gpu_summary.json: stopped runtime; literature/: retrieved primary sources.
- research/: common.py, components.py, confidence_extensions.py, trust_geometry.py, robust_confidence.py, regime_radius.py, confidence_shrinkage.py, environment_models.py, satlas_models.py, satlas_ablations.py, compact_correction.py, observation_models.py, pure_signal.py, extractors, package.py, audits, plots, reproduce.sh.
