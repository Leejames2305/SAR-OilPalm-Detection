# Session 261201-s005-open — Epoch 2

## State of play

`/app/submission` is the exact **V5 safe_spectral_sat1** nominee. Incumbent is unchanged. All estates' labels are equally trusted. Final CLI selfcheck and spatial CV PASS. No active GPU or research processes.

Official 80 m lift A/P/S **.129155 / .468494 / .315715**, composite **.304455**, delta incumbent **+.063009**, coordinates **+.286204**. Paired 3,000 fixed-OOF whole-block bootstrap composite delta interval **[+.016445,+.101268]**; AirHitam/Serting individual intervals cross zero. Versus previous nominee, L composite delta **+.036385**, conditional interval **[+.004059,+.065907]**. Selection/refit uncertainty is omitted.

Noisy V5 lift A/P/S **.113012 / .304044 / .201727**, composite **.206261**, delta incumbent **+.027908**, coordinates **+.164959**. Estate point deltas **+.040941 / −.001381 / +.044164**. Palong noninferiority and statistical promotion remain unproved. Current-session exact previous V2 composite .195107; V5 difference +.011154 is encouraging, not confirmatory. Noise SD=.005 and adaptive selection matter. Five V calls used, including one staging failure; ten intentionally unused.

All five repeated original-block assignments improve every estate over incumbent. Mean estate deltas **+.029412 / +.087857 / +.075582**, mean composite **+.064284**, range **+.045927 to +.091240**. Versus previous, composite improves all five; AirHitam improves four of five, Palong/Serting all five. Repeats reuse labels. Coarse160 composite .263716 (+.049508 incumbent); whole-block regions .275563 (+.075241); buffer80 .201938 (+.072631); buffer160 .089400 (+.031631), with AirHitam −.001769 versus incumbent. Absolute far-field performance remains modest.

Binary recall@25 A/P/S **50.00 / 80.95 / 74.07%**. Palong finds two fewer positives than incumbent despite higher AP. AirHitam is half, not a strict majority. All 98 AirHitam U trees below −3 L NDVI SD remain top-quarter; 128/132 below −2.5 do. U outcomes remain unknown. One/four-CPU fits agree exactly; target permutation <=1.11e−16. All 4,344 finite aligned U scores saved. Observed one-CPU full calls ~9–10 s, selfcheck29.57 s.

The common model combines previous oof_skill with pooled CatBoost on compact optical/height/trajectory features plus new late2026 optical point/contrast evidence. Global branch weight is .5*sigmoid((current-all-L NDVI SD−.02)/.004), giving full-L A/P/S .122675/.484464/.406158. This is a label-free saturation profile, not estate trust or measured age. Final inherited physical NDVI floor is reapplied after mixing. Every outer fold refits transforms, profile selection/confidence and gate. No disparate per-estate architectures.

13 derived tables total ~82 MiB, audited exact7220 keys/no NaNs/duplicates/forbidden names/symlinks. Final runtime requires triage_v12,dino_sar,gee_quality,temporal_optical,recent_optical. V5 staging also includes unused pigment; preserve the exact package/stage when comparing cached V noise. Pins lightgbm==4.7.0,catboost==1.2.8,threadpoolctl==3.8.0. GPU explicitly stopped at649.462 wall seconds.

## What I tried

Official80m A/P/S lift; equal-estate composite. Every candidate obeys original blocks; Middle excluded only from metric scoring. Complete tables: summary.csv,experimental_paired_deltas.csv,paired_metrics.csv; immutable OOF arrays results/. Report covers source pooling, loss definitions, signs and caveats.

| Idea | A/P/S; composite | Verdict | Evidence path |
| --- | --- | --- | --- |
| Incumbent | .099725/.385871/.238740; .241445 | Reproduced | incumbent_cv.txt; results/incumbent* |
| Exact previous oof_skill | .131309/.388343/.284558; .268070 | Reproduced; V2 .195107 | previous_cv.txt; v02_previous.json |
| Direct pooled temporal CatBoost | .042894/.371162/.341856; .251971 | AirHitam loss | direct_sweep.log |
| YetiRank temporal pooled | .033639/.259233/.168768; .153880 | Reject | direct_sweep.log |
| Kernel ridge shared/local | .052627/.406192/.311868; .256895 | AirHitam loss | direct_sweep.log |
| Joint quantile temporal logistic | .092288/.474229/.198261; .254926 | Unbalanced | hierarchy.log |
| Smooth AP/pairwise losses | See summary.csv | Poor balanced transfer; gradient checked | hierarchy.log |
| Ordinal Middle+temporal | .091170/.477524/.237498; .268730 | Mostly Palong gain | ordinal.log |
| Healthy manifold / QDA | See summary.csv | No balanced gain | manifold.log |
| Transductive feature graph | See summary.csv | Propagation/smoothing weak | graph.log |
| Native ALOS Yamaguchi/PCA | .094038/.406479/.210167; .236895 | Reject | sar_models.log |
| Independent Sentinel1 | See summary.csv | No balanced gain | sentinel1_models.log |
| Pigment/red-edge shape | See summary.csv | Strong marginals, weak conditional gains | pigment_models.log; replacement.log; compact.log |
| TabICLv2 engineered temporal pooled | .038649/.498187/.260272; .265703 | AirHitam loss; no V | foundation_engineered.log |
| Joint semiparametric shared/local boost | .066186/.465832/.308982; .280333 | AirHitam loss | joint_boost_v2.log |
| Soft block-honest capacity profiles | .094942/.458725/.350834; .301500 | V3 .175634, Palong−.030997; reject | adaptive_boost.log; v03_adaptive.json |
| Late optical direct CatBoost | .058916/.420588/.395205; .291570 | AirHitam loss | recent_models.log |
| Fixed50% late optical ensemble | .105162/.468855/.374452; .316157 | V4 .199137; extremeNDVI tail unsafe | v04_recent.json; v04_diagnostics/ |
| OOF branch scale calibration | .100723/.473662/.376393; .316926 | AirHitam operational loss; no V | honest_ensemble.log |
| Common physical floor | .104349/.467856/.369548; .313918 | Tail fixed, AirHitam weak | safe_spectral.log; tail_comparison.json |
| Saturation profile + floor | .129155/.468494/.315715; .304455 | Final V5 .206261 | v05_safe_saturation.json; final_cv.txt |

Four new covariates: sar_native(273cols),pigment(147),recent_optical(206),sentinel1(221). All extraction scripts/manifests retained. Two GPU TabICLv2 jobs evaluated150fits on actual spatial folds, not frozen image encoders. No label-derived feature asset was created. Reports/provenance contains source/checkpoint/input hashes and extraction shards. Final only consumes recent_optical among new tables.

## Dead ends

- High L performance does not imply V transfer: adaptive joint boosting .3015 loses Palong .031 on V. No V-driven per-estate rescue was attempted.
- Direct nonlinear/foundation models repeatedly underperform AirHitam. TabICLv2 improves Palong to .4982 but AirHitam falls .03865. More GPU inference or distillation was not justified.
- SmoothAP, ranking, focal, partial-negative, class/block weighting, graph propagation/manifold smoothing, healthy-condition residuals, shrinkage covariance, ordinal/multinomial and EBM do not yield a convincing balanced successor. Negative results apply to these implementations/data, not entire paradigms.
- Extra pigment/S1/native SAR features often add collinearity and management/moisture context. Strong same-sign marginal effects are insufficient. Replacing inherited optics with broad fresh lists fails. Narrow residual directions can help AirHitam but hurt other estates.
- Fixed50% late optical model passed noisy V but demoted44/98 extreme AirHitam NDVI-tail trees below top25. Final floor and saturation rule were motivated by this independent physical/operational audit. Do not remove finalfloor to chase L AP.
- OOF score-scale calibration and three-way spectral mixtures increase some local maxima, but do not provide compelling tail-safe balanced gains. Do not spend V on cosmetic package/noise sweeps.
- Initial quadrant check split original80m blocks. Audit fixed regions to original-block-centre quadrants; obsolete arrays archived legacy_region_cut_blocks and removed from final metrics. Only corrected region rows are authoritative.
- First V call failed because cp glob encountered __pycache__ and the && chain skipped dataset staging. Counted as one query. Later staging audited before calls. No sealed labels were accessed.
- Inherited triage_v12 raw rebuild remains incomplete: consolidation references not-carried compact_triage/highres_canopy/crown_mixture. Exact table/offline per-fit model is self-contained; a complete historical raw rebuild is not established.

## Open leads, ranked

1. Prospective whole-block inspection with independent positives and management/replanting history; predeclare Palong noninferiority and inspection costs. AirHitam50% recall@25 remains limiting. More V queries cannot replace outcomes.
2. Independently validate late-season condition evidence and define acquisition cutoff relative to actual label dates. Current features are retrospective throughNovember2026; no June forecasting claim.
3. Crown-resolved sensing for saturated AirHitam; 10/20m mixed pixels and old canopy/context remain imperfect. Avoid another frozen-image encoder sweep without a specific failure mechanism.
4. Restore inherited raw covariate provenance; retain new complete extraction scripts/formula manifests and source hashes. Check tails whenever mixing nonlinear branches.

## How to resume

Read REPORT.md,selection_final.json,v05_safe_saturation.json,summary.csv,experimental_paired_deltas.csv,block_bootstrap.csv,repeated_summary.csv,coarse_summary.csv,runtime_contract.json and full_profiles.json. No further V queries planned; nominee frozen, incumbent unchanged, GPU stopped. V5 exact source candidates/safe_spectral_sat1 and /shared/s005_safe_sat1; staged tables /shared/s005_datasets. Candidate source matches submission byte-for-byte, audited import_audit.json. Final reports explain adaptive-selection/noise/temporal/provenance limits.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AGENTRSI_CPUS=1 agentrsi selfcheck --submission /app/submission
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AGENTRSI_CPUS=1 agentrsi cv --submission /app/submission
OPENBLAS_NUM_THREADS=1 python /app/research/check_datasets.py
OPENBLAS_NUM_THREADS=1 python /app/research/report_tables.py
OPENBLAS_NUM_THREADS=1 python /app/research/repeated_summary.py
OPENBLAS_NUM_THREADS=1 python /app/research/write_report.py
```

research/reproduce.sh lists campaign commands. Research caches live only underreport/components and are never inference inputs; immutable OOF arrays are authoritative. Cached previous-branch scores were used only with unchanged source/data in this campaign; future source/label/covariate changes require clearing caches. Preparation may use EE or GPU; final fit_predict must stayCPU/offline. New EE extraction reads the authorized secret mount without archiving credentials. TabICLv2 metadata contains checkpointLFSsha/HFcommit/inputhashes; no neuralweights needed for final runtime.

## Artifact index

- submission/: exactV5 pipeline.py,worker.py,safety_runtime.py,combination.py,confidence.py,models.py,prior_worker.py,model_engine.py and shared feature/helper modules; config.json; requirements.txt. All non-base imports pinned; only scratch writes.
- report/REPORT.md,HANDOFF.md,selection*.json,final_source_hashes.json: decisions, caveats, immutable identity.
- summary.csv,experimental_paired_deltas.csv,paired_metrics.csv,results/*.npz: per-estate and composite AP lift, paired references, OOF/fold/group arrays. block_bootstrap.csv,safe_bootstrap.log,repeated_summary.csv,coarse_summary.csv,spatial_audit.csv,spatial_coverage.csv: uncertainty/honesty.
- v02_previous.json,v03_adaptive.json,v04_recent.json,v05_safe_saturation.json: returned noisy V evidence. 5queriesused,10unused. First failed-call detail in handoff/report.
- final_selfcheck.txt,final_cv.txt,package_equivalence.json,import_audit.json,dataset_audit.json,runtime_contract.json,fit_contract.log: contract/pins/runtime/order/CPU/tail checks.
- final_unlabelled_ranking.parquet: all4344alignedU scores; labelled_errors.parquet,error_by_block.csv,inspection_budgets.csv,figures/: operational diagnostics and exportablePNG/PDF plots.
- marginals.csv,label_regimes.csv,new_covariate_marginals.csv,anchor_conditional_weights.csv,tree_conditional_effects.csv,full_profiles.json: physical signs, collinearity, regime diagnostics.
- datasets/{sar_native,pigment,recent_optical,sentinel1}: new exact-key tables/manifests/extraction scripts; nine inherited tables unchanged. provenance/: EE shards,newsource/checkpointhashes; literature/: primary-source snapshots/statuses.
- candidates/: immutable packaged checkpoints. research/: direct/kernel/joint/graph/ordinal/objective/newcovariate/foundation experiments,packaging,audits,plots,reportgeneration,reproduce.sh. legacy_region_cut_blocks/: invalid initial quadrant sensitivity only; excluded from final claims.
