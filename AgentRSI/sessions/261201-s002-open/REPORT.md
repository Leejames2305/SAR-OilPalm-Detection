# Oil-palm triage: temporal dynamics and nested nonlinear capacity

Session `261201-s002-open`, Epoch 2. The experimental nominee is **adaptive_temporal_v1**, in `/app/submission`. The supplied `/app/incumbent` is unchanged. All three estates' ground truth is equally trusted.

## Decision

Official 80 m CV lift is **0.122454 / 0.399729 / 0.347794**, composite **0.289992**, versus incumbent **0.099725 / 0.385871 / 0.238740**, composite **0.241445**. The paired composite gain is **0.048547**. Noisy V lift is **0.106421 / 0.299584 / 0.196929**, composite **0.200978**, delta **+0.022625** versus incumbent and **+0.159676** versus coordinates.

AirHitam and Serting show clear V point-estimate gains (+0.034350/+0.039366); Palong's −0.005841 is close to the verifier's noise SD of 0.005. This is the best balanced new milestone, but **a statistically qualified promotion is not established**. The fixed-OOF block-bootstrap composite 95% interval is **[−0.016306,+0.078983]**. Each estate's interval also crosses zero. Repeated assignments reuse the same 181 positives and 61 labelled blocks; they cannot create independent evidence. Palong non-inferiority is not proven.

At a binary top-quarter budget, recall is **50.00% / 80.95% / 68.52%**. AirHitam reaches half, not a clear majority. Palong recall falls from 84.13% despite higher AP. V exposes AP only, so its operational recall is unknown. Scores are screening ranks, not infection diagnoses or calibrated probabilities.

## Data and validation

| estate | L_rows | U_rows | binary_rows | positive | middle | prevalence | blocks | NDVI_SD | height_median | neighbor_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AirHitam | 1177 | 1334 | 1177 | 64 | 0 | 0.05438 | 33 | 0.01551 | 9.04938 | 1.43487 |
| Palong | 980 | 1684 | 796 | 63 | 184 | 0.07915 | 19 | 0.03435 | 7.96296 | 4.67678 |
| Serting | 719 | 1326 | 592 | 54 | 127 | 0.09122 | 9 | 0.02516 | 0.49383 | 4.36394 |

For each estate, coordinates use the origin `(union_min_Long, union_min_Lat)` and union mean latitude from authorized L∪U. East=(Long−origin_Long)×111320×cos(mean_Lat), north=(Lat−origin_Lat)×110540. Original groups are floor(east/80)×100000+floor(north/80). GroupKFold(5) uses all L rows before binary filtering, exactly matching the CLI. `Middle` is excluded from every scored metric. Auxiliary ordinal experiments use Middle only in training. No sealed labels or split assignments were accessed.

AP is sklearn's tie-aware step-function average precision; lift subtracts binary prevalence, with equal estate weight. Coordinates-only is training-standardized distance-weighted 15-NN. Inspection budgets use fractional tie averaging. Random-tree CV and accuracy are not selection criteria.

Frozen repeat seeds 201–210 shuffle complete original blocks. Coarse 160 m groups join 2×2 original cells; quadrants partition complete cells at cell-index medians. Buffers remove training trees within 80/160 m of held-out trees. `fold_audit.csv` audits 222 outer folds: zero shared original groups, every row held out exactly once.

**Corrected diagnostic:** early buffer160 code skipped folds with ≤1 training positive, omitting 238 AirHitam and 123 Serting observations. Those incomplete early log scores are invalid. The corrected evaluator retains all test rows, using a common zero score only for single-class training. Final buffer160 tables are recomputed (`buffer160_correction.log`, `selected_buffer160_correction.log`). Official CV, repeats, block160, quadrants and buffer80 were unaffected. Sparse far-field folds remain fragile.

## Unified model and stand profiles

All estates use the same ridge-logistic plus pooled shallow-tree family. The inherited anchor combines raw NDVI and quadratic geometry, optical condition and local contrasts, uncertainty-floored historical canopy descriptors, native crown-mixture covariates, and training-only eight-PC blocks of 2025 local AlphaEarth and October DINO-SAR. Class-balanced ridge fitting uses a prior on conditional optical coefficients learned from the other two equally trusted estates.

The new nonlinear branch uses 25 static physical/crown features and 35 temporal summaries. It excludes coordinates, static AlphaEarth and generic DINO dimensions. Each source estate is standardized on its own training covariates, clipped at ±4, and given equal total class-balanced loss weight. Target reference predictions match the branch score scale to the anchor before blending. Depth-2, four-leaf trees capture interactions while limiting capacity. The inherited capped upward-only low-NDVI floor protects extreme tails.

Temporal features use April 15–August 15 composites for 2020–2026 from harmonized Sentinel-2 SR and CloudScore+. Per-scene NDVI, NDRE, NDMI, NBR, PSRI, EVI2 and NIRv are quality masked and median composited, with a same-window SCL fallback. Pixel-minus-40 m focal mean defines local contrast. Each index contributes a seven-year slope, recent anomaly (2026 minus mean 2024–2025), acceleration proxy, 2026 minus 2020 difference, and temporal SD. These are stand-dynamics covariates; management and replanting can create the same trajectories as disease.

Eight globally fixed templates vary ridge C (.06/.15/.3), optical prior strength (.25/1/4), clipping, geometry, optical/canopy/embedding/SAR/crown weights, branch blend (.25/.5), and tree capacity (120 trees/lambda20 or 200/lambda40). Historical training canopy median <2 m gates low-canopy templates. Three inner folds hold original 80 m blocks disjoint; pooled inner AP selects a template with a .005 surcharge for departing from reference. Outer labels never enter that selection. Full-L choices are:

| estate | selected | controls |
| --- | --- | --- |
| AirHitam | source_regularized | {'normalize': True, 'source_weight': 1.0, 'extra': ['temp_contrast'], 'blend': 0.5, 'C': 0.3, 'pool_strength': 4.0, 'clip': 3.0} |
| Palong | capacity | {'normalize': True, 'source_weight': 1.0, 'extra': ['temp_contrast'], 'blend': 0.5, 'trees': 200, 'l2': 40.0} |
| Serting | low_context | {'normalize': True, 'source_weight': 1.0, 'extra': ['temp_contrast'], 'blend': 0.5, 'C': 0.15, 'context_weight': 0.5, 'clip': 3.0} |

These choices are selector outcomes, not estate-name branches. Historical height is not measured 2026 stand age. Union height medians differ from prior binary-L medians because population support differs. The complete low-dimensional dictionary is in `submission/worker.py`.

## Research campaign

The campaign explored distinct information and fitting mechanisms. Results are exploratory after adaptive reuse of L. `summary.csv` includes every completed recipe's per-estate/composite lift and paired deltas against incumbent and coordinates; `experiments.csv` adds ROC, recall25 and enrichment10. Frozen configurations are under `research/*configs.json`; immutable OOF arrays are under `report/results`.

1. **Optical trajectories and season controls.** Extracted 2020–2026 matched seasons and wet windows (7220×153), plus early/mid/late 2025–2026 windows (7220×93). Direct trajectories often help Palong and hurt AirHitam. Pooled nonlinear temporal contrasts improve all estates on L; fixed global settings lose Palong on V. Later imagery ends 2026-11-14 and supports retrospective screening, not forecasting before acquisition.
2. **Embedding dynamics.** Added 2020–2022 AlphaEarth (7220×387) to carried 2023–2025 data. Long drift, acceleration, norm and growth features did not yield balanced gains. Embedding components are semantic context, not physical disease indices.
3. **Native L-band structure and learned patches.** Both dates' power, HAlpha and Yamaguchi provide crown/ring statistics, fractions and change (7220×243). Signed Yamaguchi dB values are retained, cross-masked with positive finite power support; all 3×3 windows have nine valid pixels. A label-free T4 denoising encoder learned 32-dimensional codes from registered 7×7 (~45 m) eleven-channel patches, both dates jointly. Latents, changes, reconstruction errors and raw-patch PCA controls form 7220×197 features. Native structural change and the new encoder underperform; small static October gains are unbalanced. This is a distinct mechanism from the carried RGB-pretrained SAR DINO.
4. **Long SAR histories.** Extracted seven ascending Sentinel-1 years (7220×52), and 2020/2022/2024 JAXA 25 m L-band mosaics (7220×18). They test multi-year growth beyond the closed 12-month experiment. Neither adds a balanced gain. Coarse L-band support mixes crowns; masked Palong observations use covariate-only estate/year median imputation with support flags. Native sigma0 and JAXA gamma0 are never subtracted as equivalent acquisitions.
5. **Losses and nonlinear geometry.** Tested shallow local/pooled trees, within-estate LambdaRank, Nyström RBF, splines, restricted interactions, ordinal shared-slope and multinomial Middle losses. Most gains are estate-specific. The analytic smooth-AP gradient passed finite differences (error 7.0e−9), but optimizing that surrogate reduced spatial AP. No generic MLP or optical RGB-DINO sweep was repeated.
6. **Transfer, manifold and capacity controls.** Source-only nonlinear transfer, joint hierarchical optical partial pooling, block-honest cross-estate residual offsets, healthy-reference trajectories conditioned on historical structure, harmonic feature graphs, score smoothing, profile averaging and null-aware selection were evaluated. Source-only and ranking models improve L but lose Palong V. Feature graphs are weaker. Profile averaging is below the selected model on L; adding the incumbent as an inner null option also underperforms. Cross-fitted residual and normative additions do not displace the checkpoint.

Representative official 80 m results follow. The previous session's selector is only a comparator, not the acceptance baseline.

| model | AirHitam | Palong | Serting | composite | delta_inc_composite | delta_coords_composite |
| --- | --- | --- | --- | --- | --- | --- |
| adaptive_temporal | 0.12245 | 0.39973 | 0.34779 | 0.28999 | 0.04855 | 0.27174 |
| null_aware_temporal | 0.11514 | 0.39688 | 0.34779 | 0.28660 | 0.04516 | 0.26835 |
| temporal_selected_static_branch | 0.11901 | 0.38906 | 0.34803 | 0.28537 | 0.04392 | 0.26712 |
| adaptive_static | 0.11415 | 0.38725 | 0.35117 | 0.28419 | 0.04274 | 0.26594 |
| pooled_temp_contrast_0.5 | 0.12459 | 0.44082 | 0.28479 | 0.28340 | 0.04196 | 0.26515 |
| transfer_static_0.0 | 0.11773 | 0.43464 | 0.29356 | 0.28198 | 0.04053 | 0.26373 |
| profile_average_temporal | 0.12675 | 0.41539 | 0.30331 | 0.28182 | 0.04037 | 0.26357 |
| pooled_s1_consensus_0.5 | 0.11166 | 0.43407 | 0.28363 | 0.27645 | 0.03501 | 0.25820 |
| ranker_lambdarank_200_0.25 | 0.11418 | 0.41604 | 0.28737 | 0.27253 | 0.03108 | 0.25428 |
| monotone_conditional_static | 0.11624 | 0.41248 | 0.27338 | 0.26737 | 0.02592 | 0.24912 |
| pooled_tree_True_1.0_0.5 | 0.11733 | 0.39345 | 0.28884 | 0.26654 | 0.02509 | 0.24829 |
| normative_tree_0.25 | 0.10951 | 0.41101 | 0.26713 | 0.26255 | 0.02110 | 0.24430 |
| temp_point_direct_w0.1 | 0.09303 | 0.41943 | 0.25282 | 0.25509 | 0.01365 | 0.23684 |
| previous | 0.10797 | 0.38587 | 0.26343 | 0.25242 | 0.01098 | 0.23417 |
| temp_contrast_direct_w0.1 | 0.08441 | 0.41877 | 0.25222 | 0.25180 | 0.01036 | 0.23355 |
| late_accel_r0_w0.15 | 0.10656 | 0.39148 | 0.25730 | 0.25178 | 0.01033 | 0.23353 |
| lband_trajectory_w0.15 | 0.12147 | 0.38523 | 0.24723 | 0.25131 | 0.00986 | 0.23306 |
| graph_30 | 0.10786 | 0.38324 | 0.25606 | 0.24906 | 0.00761 | 0.23080 |
| ae_velocity_w0.15 | 0.09782 | 0.39521 | 0.24726 | 0.24676 | 0.00532 | 0.22851 |
| longae_drift_w0.15 | 0.10596 | 0.38433 | 0.24580 | 0.24537 | 0.00392 | 0.22711 |
| sar_oct_w0.15 | 0.10486 | 0.38125 | 0.24913 | 0.24508 | 0.00364 | 0.22683 |
| native_oct_pca_w0.15 | 0.10067 | 0.38090 | 0.24836 | 0.24331 | 0.00186 | 0.22506 |
| native_oct_w0.15 | 0.09629 | 0.38097 | 0.25129 | 0.24285 | 0.00141 | 0.22460 |
| longae_norm_w0.15 | 0.09895 | 0.39729 | 0.23205 | 0.24277 | 0.00132 | 0.22452 |
| interaction_0.05 | 0.09922 | 0.38642 | 0.24218 | 0.24261 | 0.00116 | 0.22436 |
| multinomial_0.1 | 0.09647 | 0.38830 | 0.24190 | 0.24222 | 0.00078 | 0.22397 |
| incumbent | 0.09973 | 0.38587 | 0.23874 | 0.24145 | 0.00000 | 0.22319 |
| kernel_0.01_0.1 | 0.08935 | 0.39155 | 0.24302 | 0.24131 | -0.00014 | 0.22306 |
| hierarchical_all_4.0 | 0.09666 | 0.38815 | 0.23011 | 0.23831 | -0.00314 | 0.22006 |
| softap_w0.25_t1.0 | 0.09752 | 0.38679 | 0.22930 | 0.23787 | -0.00358 | 0.21962 |
| ordinal_0.1 | 0.08891 | 0.38542 | 0.23801 | 0.23745 | -0.00400 | 0.21920 |
| sar_compact_w0.15 | 0.09452 | 0.38091 | 0.23395 | 0.23646 | -0.00499 | 0.21821 |
| native_change_w0.15 | 0.08817 | 0.38087 | 0.23219 | 0.23374 | -0.00770 | 0.21549 |
| manifold_tFalse_k15_b0.25 | 0.08624 | 0.37451 | 0.23770 | 0.23282 | -0.00863 | 0.21457 |
| s1_trajectory_w0.15 | 0.06703 | 0.36017 | 0.23389 | 0.22036 | -0.02108 | 0.20211 |
| coords | 0.01455 | 0.05280 | -0.01260 | 0.01825 | -0.22319 | 0.00000 |

## V evidence and clean ablations

V adds cached Gaussian noise SD .005 per content hash. These are adaptive validation point estimates, not independent confirmations or confidence intervals. No estate-wise V coordinate-ascent, tail-threshold grid or cosmetic hash rescore was used. Query 1 failed before scoring because isolated LightGBM lacked system libgomp; query 2 retried the unchanged statistical model with portable packaging.

| file | valid | AirHitam | Palong | Serting | composite | delta_incumbent | delta_coords |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v01_pooled.json | False |  |  |  |  |  |  |
| v02_pooled_portable.json | True | 0.11086 | 0.27571 | 0.17488 | 0.18715 | 0.00880 | 0.14585 |
| v03_temporal_hybrid.json | True | 0.11761 | 0.26692 | 0.16838 | 0.18430 | 0.00595 | 0.14300 |
| v04_ranker.json | True | 0.08100 | 0.28221 | 0.17263 | 0.17861 | 0.00026 | 0.13731 |
| v05_source_only.json | True | 0.10276 | 0.27214 | 0.16547 | 0.18012 | 0.00177 | 0.13882 |
| v06_monotone.json | True | 0.10786 | 0.26959 | 0.18078 | 0.18607 | 0.00772 | 0.14477 |
| v07_adaptive_temporal.json | True | 0.10642 | 0.29958 | 0.19693 | 0.20098 | 0.02262 | 0.15968 |
| v08_adaptive_static_ablation.json | True | 0.11692 | 0.26254 | 0.20613 | 0.19520 | 0.01684 | 0.15389 |
| v09_locked_feature_ablation.json | True | 0.12708 | 0.27376 | 0.18544 | 0.19543 | 0.01707 | 0.15413 |

V8 removes temporal features and also changes inner profile choices, so it does not isolate temporal inference value. V9 keeps V7's temporal inner selector but removes temporal columns from final nonlinear fits. Its lift is .127084/.273762/.185438, composite .195428; Palong loses .031663 versus incumbent. The full V7 model is .025822 higher on Palong, .011491 higher on Serting and .020664 lower on AirHitam than this ablation, subject to noise. Thus temporal features contribute to balanced ranking but are not uniformly beneficial. They do not establish a disease-specific causal mechanism. Nine queries were used, including one failure; six remain intentionally unused.

## Robustness and uncertainty

| model | protocol | AirHitam | Palong | Serting | composite |
| --- | --- | --- | --- | --- | --- |
| adaptive_temporal | block160 | 0.04782 | 0.41085 | 0.24793 | 0.23553 |
| coords | block160 | 0.00642 | 0.01751 | -0.00930 | 0.00488 |
| incumbent | block160 | 0.03289 | 0.36626 | 0.24347 | 0.21421 |
| adaptive_temporal | buffer160 | 0.01530 | 0.17286 | 0.13194 | 0.10670 |
| coords | buffer160 | -0.00737 | 0.01334 | -0.01546 | -0.00316 |
| incumbent | buffer160 | 0.02930 | 0.05134 | 0.09266 | 0.05777 |
| adaptive_temporal | buffer80 | 0.03309 | 0.33241 | 0.18921 | 0.18491 |
| coords | buffer80 | -0.00540 | 0.05649 | 0.01592 | 0.02234 |
| incumbent | buffer80 | 0.01981 | 0.25114 | 0.11698 | 0.12931 |
| adaptive_temporal | quad | 0.09163 | 0.45363 | 0.28081 | 0.27536 |
| coords | quad | -0.00642 | 0.05387 | 0.01222 | 0.01989 |
| incumbent | quad | 0.07202 | 0.39870 | 0.13025 | 0.20032 |

| estate | assignments | mean_delta | min_delta | max_delta | wins | ties |
| --- | --- | --- | --- | --- | --- | --- |
| AirHitam | 10 | 0.02447 | 0.01531 | 0.04254 | 10 | 0 |
| Palong | 10 | 0.05932 | 0.03707 | 0.08738 | 10 | 0 |
| Serting | 10 | 0.05267 | 0.00445 | 0.08674 | 10 | 0 |
| composite | 10 | 0.04549 | 0.03900 | 0.05270 | 10 | 0 |

| reference | estate | point_delta | lo95 | hi95 | fraction_positive | valid |
| --- | --- | --- | --- | --- | --- | --- |
| incumbent | AirHitam | 0.02273 | -0.00959 | 0.05519 | 0.91575 | 4000 |
| incumbent | Palong | 0.01386 | -0.03013 | 0.06314 | 0.79075 | 4000 |
| incumbent | Serting | 0.10905 | -0.07827 | 0.18525 | 0.84500 | 4000 |
| incumbent | composite | 0.04855 | -0.01631 | 0.07898 | 0.90975 | 4000 |
| coords | AirHitam | 0.10790 | -0.00625 | 0.23230 | 0.96425 | 4000 |
| coords | Palong | 0.34693 | 0.12940 | 0.46929 | 0.99875 | 4000 |
| coords | Serting | 0.36039 | 0.13449 | 0.50752 | 1.00000 | 4000 |
| coords | composite | 0.27174 | 0.15496 | 0.34727 | 1.00000 | 4000 |

The bootstrap makes 4000 independent whole-block multinomial draws within estates, seed 26120102, with identical weights across paired models. It reuses fixed OOF scores. It omits refitting, adaptive model selection, V adaptation, future-year and independent-estate uncertainty. Its interval cannot support promotion.

The 103 m DINO footprint and 80 m optical background diameter can overlap across adjacent 80 m blocks. Coarse and buffered tests disclose that dependence; a 160 m buffer gives a stronger check. Inherited global crown-mixture inversion is transductive, so even buffers do not prove independence of every covariate. Sparse far-field models should not be called deployment-ready on these results.

## Signs, errors and inspection overhead

Conditional ridge NDRE-contrast coefficients are negative across estates (−.5665/−.5831/−.4200), as are NDVI contrasts (−.2376/−.5880/−.7202). Conditional green/red coefficients are positive (.9129/1.3243/.9845). qNDVI and NDMI signs vary. `conditional_weights.csv` and `core_marginal_signs.csv` separate conditional weights from marginal associations; hard marginal-sign source filtering is not treated as a cure for collinearity.

Temporal NDRE-contrast slope has descriptive Cohen's d approximately −.519/−.133/−.595; its 2026−2020 difference is −.381/−.170/−.580. Many other trajectory signs flip. `new_feature_marginals.csv` and `new_feature_signs.csv` record this. Full-L associations are not held-out validation.

Covariate diagnostics put about 19.6% of AirHitam U above the L 95% Mahalanobis threshold, versus 5.0% Palong and 6.6% Serting. AirHitam U has wider optical dispersion. This is not access to V outcomes. Palong's V mismatch cannot be explained by distrust of labels or a large observed L/U covariate shift. Management history and independent block labels remain necessary.

At a binary top-quarter inspection budget:

| model | estate | recall | enrichment | expected_inspections | expected_true | expected_false | false_per_found |
| --- | --- | --- | --- | --- | --- | --- | --- |
| incumbent | AirHitam | 0.45312 | 1.81250 | 294.25000 | 29.00000 | 265.25000 | 9.14655 |
| incumbent | Palong | 0.84127 | 3.36508 | 199.00000 | 53.00000 | 146.00000 | 2.75472 |
| incumbent | Serting | 0.68519 | 2.74074 | 148.00000 | 37.00000 | 111.00000 | 3.00000 |
| adaptive_temporal | AirHitam | 0.50000 | 2.00000 | 294.25000 | 32.00000 | 262.25000 | 8.19531 |
| adaptive_temporal | Palong | 0.80952 | 3.23810 | 199.00000 | 51.00000 | 148.00000 | 2.90196 |
| adaptive_temporal | Serting | 0.68519 | 2.74074 | 148.00000 | 37.00000 | 111.00000 | 3.00000 |

Middle-inclusive budgets are also recorded, but unknown Middle outcomes are not called false positives. Final AirHitam U Spearman(score,−NDVI)=**+.465543**. Its 132 trees below −2.5 training SD average the 86.12th risk percentile; 93.18% are in the top quarter. All 98 below −3 SD are in the top quarter, averaging 87.88th percentile. The incumbent was already tail-safe; these diagnostics do not imply infection. Predictions for all 4344 U rows are in `final_unlabelled_ranking.parquet`.

Exported PNG/PDF figures under `report/figures` show inspection curves and the L-to-V mismatch.

## Execution and reproducibility

The entrypoint is `submission/pipeline.py`, with shared inference/profile logic in `worker.py` and the inherited anchor in `model_engine.py`. Requirements exactly pin **lightgbm==4.7.0** and **threadpoolctl==3.8.0**; remaining imports are base or standard library. Runtime uses `ctx["cpus"]` and loads all features through `ctx["datasets_dir"]`.

The isolated image lacks system libgomp. The wrapper copies the already-installed base sklearn wheel's bundled OpenMP library into scratch under its standard name, then launches a fresh CPU worker with scratch-local LD_LIBRARY_PATH. No download, system mutation, symlink or artifact write is needed. Successful V calls verify this portability fix; local selfcheck alone did not reveal the dependency.

Final selfcheck and CLI CV pass. Fresh four-CPU processes return aligned finite float64 arrays for all estates, with zero differences against one-CPU reference predictions, about .3 GiB maximum child RSS and under 20 s/estate in the recorded run. `packaging_equivalence.json`, `fresh_runtime_contract.json`, `final_selfcheck.txt`, `final_cv.txt` and `import_audit.json` hold evidence. Submission code is byte-identical to V7's package; no cosmetic V rescore is needed.

Required inference tables are **triage_v12, dino_sar, gee_quality, temporal_optical**. Fifteen retained tables total about 80.76 MiB; each has 7220 exact unrounded keys, zero NaNs/nonfinite/duplicates/forbidden names, and no symlinks. Only tables, manifests and extraction scripts are under datasets. Weights, PCA transforms, patches and logs stay under report/research. Every new source has a manifest and extraction script. GEE table computations worked; NICFI was inaccessible and raster thumbnail permission was denied. Credentials remained in the secret mount and were never archived.

One T4 job completed successfully; total GPU wall use was 65.894 s and the VM was explicitly stopped. The remote PyTorch version was not captured, so byte-identical neural retraining is not claimed. Exact outputs/weights and hashes are retained under `report/provenance/sar_native`. No GPU/torch dependency exists at inference. The inherited triage_v12 table is self-contained for inference, but missing older raw compact/canopy provenance prevents claiming a complete raw rebuild of that inherited asset.

## Primary sources

- [Harmonized Sentinel-2 SR catalogue](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) documents SR scaling and baseline 04.00 harmonization; [CloudScore+](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED) provides the quality covariate.
- Brown et al., [AlphaEarth Foundations](https://arxiv.org/abs/2507.22291), and the [annual embedding catalogue](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) motivate temporal context, not disease-specific dimension meanings. API availability was checked directly through 2025.
- [Sentinel-1 GRD](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) and [JAXA PALSAR EPOCH](https://developers.google.com/earth-engine/datasets/catalog/JAXA_ALOS_PALSAR_YEARLY_SAR_EPOCH) document scales and calibration. These are coarse stand context, not crown-resolution replacements for provided ALOS-2.
- Ke et al., [LightGBM](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), NeurIPS 2017, is the model reference. Its [official FAQ](https://lightgbm.readthedocs.io/en/stable/FAQ.html) describes runtime issues including OpenMP.
- [Early Detection of Ganoderma boninense in Oil Palm Seedlings Using Support Vector Machines](https://doi.org/10.3390/rs12233920), Remote Sensing 2020, supplies spectral motivation, not validation of estate-scale 10 m triage. Publisher full text returned 403; publisher metadata/abstract were obtained through Crossref. No published accuracy is transferred to this task.
- Roberts et al., [Cross-validation strategies for structured data](https://doi.org/10.1111/ecog.02881), Ecography 2017, motivates spatial validation. The exact operational block protocol here is user-specified and locally audited.

Retrieved primary pages, metadata and access statuses are archived under `report/literature`. The next useful evidence is prospective whole-block field inspection, stand-management history and independent estate/year labels, rather than more adaptive V searches.
