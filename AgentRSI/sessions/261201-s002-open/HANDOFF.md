# Session 261201-s002-open — Epoch 2

## State of play

`/app/submission` contains the **adaptive_temporal_v1** experimental nominee: a shared pooled shallow-LightGBM/ridge family with nested original-block CV selecting low-dimensional profiles. All estate labels are equally trusted. The incumbent is unchanged. **No statistically qualified promotion is established.**

Official 80 m lift A/P/S **.122454/.399729/.347794**, composite **.289992**, paired delta incumbent **+.048547**, coordinates **+.271741**. Noisy V7 **.106421/.299584/.196929**, composite **.200978**, delta incumbent **+.022625**, coordinates **+.159676**. V deltas are A+.034350/P−.005841/S+.039366; Palong's loss is near noise scale, not proven non-inferiority.

Completed frozen repeats: 10 assignments, mean composite delta +0.045488, 10 wins.

Fixed-OOF bootstrap composite 95% **[−.016306,+.078983]**; all estate intervals cross zero. Only 33/19/9 original L blocks support these estimates. Repeats reuse labels. Binary top25 recall **50.00/80.95/68.52%**, versus incumbent45.31/84.13/68.52%. AirHitam majority capture remains unmet; Palong recall declines despite higher AP.

AirHitam U Spearman(score,−NDVI)=**+.465543**. Its132 trees below−2.5SD average the86.12th risk percentile,93.18% topquarter; all98 below−3SD are in the topquarter. Unknown U labels remain unknown. Aligned4344 scores are in `final_unlabelled_ranking.parquet`.

Final CLI selfcheck/CV and fresh-process contract pass. Four CPUs take approximately12/15/19s per estate, with~.3GiB child RSS. Research, packaged, one-CPU and four-CPU predictions match exactly on all U rows. Submission source matches verified V7. Pins: lightgbm==4.7.0, threadpoolctl==3.8.0. Required tables: triage_v12,dino_sar,gee_quality,temporal_optical. Scratch-only worker packaging resolves missing libgomp from the installed base sklearn wheel.

Nine V queries used, including one packaging failure; six remain. One T4 job completed,65.894GPU wall seconds, VM explicitly stopped. Fifteen feature tables total80.76MiB, each7220 exact keys, zero NaNs/nonfinite/duplicates/forbidden names/symlinks. New assets: temporal_optical,late_optical,sar_structure,sar_native,s1_history,ae_history,lband_history.

## What I tried

Official 80 m A/P/S lift; composite. Related recipes are exploratory L reuse, not independent confirmations.

| idea | A/P/S; composite | evidence |
| --- | --- | --- |
| incumbent | 0.099725/0.385871/0.238740; 0.241445 | report/summary.csv, results/incumbent__official__*.npz |
| pooled_tree_True_1.0_0.5 | 0.117326/0.393450/0.288840; 0.266539 | report/summary.csv, results/pooled_tree_True_1.0_0.5__official__*.npz |
| pooled_temp_contrast_0.5 | 0.124591/0.440823/0.284788; 0.283401 | report/summary.csv, results/pooled_temp_contrast_0.5__official__*.npz |
| ranker_lambdarank_200_0.25 | 0.114182/0.416037/0.287370; 0.272530 | report/summary.csv, results/ranker_lambdarank_200_0.25__official__*.npz |
| transfer_static_0.0 | 0.117727/0.434641/0.293565; 0.281978 | report/summary.csv, results/transfer_static_0.0__official__*.npz |
| monotone_conditional_static | 0.116240/0.412477/0.273381; 0.267366 | report/summary.csv, results/monotone_conditional_static__official__*.npz |
| adaptive_static | 0.114154/0.387246/0.351169; 0.284190 | report/summary.csv, results/adaptive_static__official__*.npz |
| adaptive_temporal | 0.122454/0.399729/0.347794; 0.289992 | report/summary.csv, results/adaptive_temporal__official__*.npz |
| temporal_selected_static_branch | 0.119014/0.389060/0.348033; 0.285369 | report/summary.csv, results/temporal_selected_static_branch__official__*.npz |
| profile_average_temporal | 0.126752/0.415390/0.303311; 0.281818 | report/summary.csv, results/profile_average_temporal__official__*.npz |
| normative_tree_0.25 | 0.109506/0.411009/0.267126; 0.262547 | report/summary.csv, results/normative_tree_0.25__official__*.npz |
| null_aware_temporal | 0.115140/0.396879/0.347794; 0.286604 | report/summary.csv, results/null_aware_temporal__official__*.npz |

New mechanisms covered multi-year S2 local contrasts, seasonal decline, earlier AlphaEarth drift, two-date Yamaguchi/HAlpha structure, registered45m polarimetric denoising embeddings with raw-patch PCA controls, seven-year ascending S1, and historical25m L-band. Models included pooled trees, pairwise ranking, ordinal Middle losses, kernels/splines, conditional monotonicity, source-only transfer, hierarchical pooling, feature graphs, block-honest residual offsets, normative healthy trajectories, profile averaging and null-aware selection.

V2 pooled .187151, V3 temporal global .184300, V4 LambdaRank .178614, V5 source-only .180125 and V6 conditional-monotone .186074 all lose Palong materially. V7 nested temporal is the checkpoint. V8 removes temporal features and reselects profiles: .195196, Palong−.042889. V9 holds temporal profile selection fixed but removes temporal inference features: .195428, Palong−.031663. V7−V9 is A−.020664/P+.025822/S+.011491, subject to noise; temporal features help balance but are not uniformly beneficial. Exact records: `v01…v09*.json`, `verifier_summary.csv`.

Full-L choices are AirHitam source_regularized (C.3,prior strength4,clip3), Palong capacity (200trees,lambda40), Serting low_context (C.15,context.5,clip3); nonlinear blend.5. These are L-selected outcomes, not estate-wise V choices. Historical canopy<2m gates templates. Conditional NDRE contrast stays negative and green:red positive across estates; many other signs flip.

## Dead ends

- Fixed global nonlinear and ranking models can win all ten L repeats and coarse holdouts yet lose Palong V. Do not infer external transfer from repeated L wins or blame equally trusted labels.
- Native structural change, the new denoising encoder, long AlphaEarth drift, multi-year S1 and25m L-band are weak or unbalanced. Extraction handles signed dB and registration correctly; this does not prove finer imagery cannot help.
- Feature graphs, ordinal/multinomial Middle losses, RBF/splines, smooth AP loss and joint pooling do not beat the balanced checkpoint. Wider grids need a new mechanism.
- Profile averaging, null-aware selection, block-honest residual corrections and healthy-conditioned trajectories underperform the nominee on L. No V was spent on weak controls.
- Initial buffer160 code skipped sparse-positive folds, omitting238AirHitam/123Serting rows. Earlier buffer160 logs are invalid. Corrected complete results use a common zero score only for single-class training. Official/repeats/block160/quad/buffer80 are unaffected. Corrected nominee buffer160 A/P/S .015297/.172864/.131942, composite .106701; AirHitam loses to incumbent .029301. Disclose this far-field limit.
- NICFI is inaccessible; thumbnail downloads are denied. GEE table computations work. Do not retry permissions blindly.
- Inherited triage_v12 raw provenance is incomplete. Offline inference/model refits are self-contained, but a complete raw rebuild is not demonstrated. Remote PyTorch version was not captured; exact encoder outputs/weights/hashes are retained.

## Open leads, ranked

1. Independent prospective whole-block labels and management/replanting history. Palong's L-to-V mismatch and wide intervals dominate uncertainty; more adaptive V searches cannot resolve this.
2. Prospectively test temporal local contrasts with frozen profiles. The locked ablation supports balanced utility, but AirHitam loses from the temporal branch. Separate management from pathogen progression.
3. Improve AirHitam majority capture with reasonable inspection overhead. Current top25 recall is50%; require held-out budget metrics, not threshold tuning.
4. Finer current optical/structural imagery or SAR-specific pretraining that demonstrably preserves disease signal. The45m denoising encoder mostly compressed nuisance structure.
5. Restore historical canopy provenance and actual stand ages. Historical height is not current age.

## How to resume

Read REPORT.md,selection.json,verifier_summary.csv,repeated_summary.csv,block_bootstrap.csv,fold_audit.csv and final checks. Preserve V7 unless a new mechanism meets balanced acceptance criteria. No active GPU; six V queries remain. Avoid estate-wise V coordinate ascent.

```bash
agentrsi selfcheck --submission /app/submission
agentrsi cv --submission /app/submission
OPENBLAS_NUM_THREADS=1 python /app/research/summarize.py
OPENBLAS_NUM_THREADS=1 python /app/research/resume_report.py
OPENBLAS_NUM_THREADS=1 python /app/research/uncertainty.py
OPENBLAS_NUM_THREADS=1 python /app/research/operational.py
OPENBLAS_NUM_THREADS=1 python /app/research/audit.py
```

`research/reproduce.sh` lists principal commands. `common.evaluate` uses cached OOF arrays; `force=True` explicitly refits. Repeat seeds201–210, bootstrap seed26120102. All runtime tables load through ctx datasets_dir. New assets have extraction scripts/manifests. SAR reproduction is prepare.py→remote encode_gpu.py→compress.py; weights/PCA/metadata live under report/provenance, outside datasets. Authorized GEE environment is required only for preparation.

## Artifact index

- `submission/`: pipeline.py wrapper,worker.py shared model/profiles,model_engine.py anchor,requirements.txt,config.json. `candidates/adaptive_temporal_v1/`: immutable V7 source.
- `report/REPORT.md,HANDOFF.md,selection.json,verified_source_equivalence.json`: decision, limits and hashes.
- `report/experiments.csv,summary.csv,repeated_summary.csv,block_bootstrap.csv,bootstrap_method.json`: paired metrics/uncertainty. `results/`: OOF scores,folds,original groups.
- `report/v01…v09*.json,verifier_summary.csv,verifier_final_budget.json`: actual verifier evidence; V1 has no score.
- `report/regimes.csv,full_L_selected_profiles.json,conditional_weights.csv,core_marginal_signs.csv,new_feature_*.csv,domain_*.csv,error_feature_summary.csv,labelled_error_map.parquet`: feature,sign,domain and error diagnostics.
- `report/inspection_budgets.csv,final_tails.csv,final_unlabelled_ranking.parquet,figures/`: triage outputs and PNG/PDF figures.
- `report/final_selfcheck.txt,final_cv.txt,packaging_equivalence.json,fresh_runtime_contract.json,import_audit.json,dataset_audit.json,fold_audit.csv`: contract and hygiene evidence.
- `datasets/`:15 strict feature tables/manifests/extraction scripts. `report/provenance/`: shards,hashes,encoder weights/PCA. `report/literature/`: primary sources,metadata and access statuses.
- `research/`: engines,frozen configurations,packagers,audits,summary/report writers,reproduce.sh and preparation requirements.
