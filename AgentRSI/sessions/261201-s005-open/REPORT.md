# Oil-palm disease triage under spatial transfer

Session 261201-s005-open, Epoch 2. Final nominee: **safe_spectral_sat1**, the exact immutable V5 package. The supplied incumbent is unchanged. All three estates' labels receive equal trust, and each estate receives equal weight in the primary metric. Outputs are ranking scores, not calibrated disease probabilities or pathogen diagnoses.

## Final outcome and limits

Official 80 m spatial CV composite lift is **0.304455**, versus incumbent **0.241445** and coordinates-only **0.018251**. Paired gains are +0.063009 and +0.286204. Final noisy V composite is **0.206261**, with deltas **+0.027908** versus incumbent and **+0.164959** versus coordinates. V estate deltas are AirHitam +0.040941, Palong −0.001381, Serting +0.044164. These meet the predeclared practical gate of two material point gains and no material point loss. Palong noninferiority and statistical promotion are not established.

The previous nominee reproduces at L composite 0.268070 and current-session noisy V 0.195107. Final versus previous L gain is +0.036385, with conditional fixed-OOF block interval [+0.004059, +0.065907]; V point difference is +0.011154. Adaptive selection, reused L outcomes and verifier noise prevent a confirmatory superiority claim. The earlier session's reported V value used a different cached noise realization/package context; it is not evidence of raw-score drift. No V block-bootstrap or top-budget outcomes were exposed.

| estate | lift | ap | prevalence | recall25 | enrich10 | roc |
| --- | --- | --- | --- | --- | --- | --- |
| AirHitam | 0.129155 | 0.183531 | 0.054376 | 0.500000 | 3.078125 | 0.622796 |
| Palong | 0.468494 | 0.547639 | 0.079146 | 0.809524 | 6.349206 | 0.899088 |
| Serting | 0.315715 | 0.406931 | 0.091216 | 0.740741 | 5.000000 | 0.821217 |

AirHitam still misses half its positives at 25% inspection. Palong AP improves on L, but recall25 falls from 53/63 to 51/63 positives versus incumbent. Serting captures 40/54 versus 37/54. Binary budgets exclude Middle trees; unknown Middle status in deployment changes the actual inspection workload.

## One unified pipeline

All estates use the same architecture, feature pipeline, objectives and gates. There are no estate-specific architectures or trust scores.

The first branch is the exact previous `oof_skill` model. Its anchor is class-balanced ridge logistic regression on standardized raw NDVI and local coordinates, quadratic terms, 12 compact optical features, eight training-only PCs of AlphaEarth 2025 local contrasts, historical height with uncertainty floors, nine crown-mixture indices, and eight training-only PCs of October SAR DINO features. Default C is .15. Optical coefficients shrink toward source-estate fits. Those source fits never depend on target-estate labels.

The inherited shallow-LightGBM/ridge hybrid selects among compact profiles using three-fold original-block CV with a .005 alternative penalty. Historical median canopy height below 2 m gates eligibility of a low-canopy profile. Three-fold block-OOF AP lift estimates anchor skill; the common trust weight is clip(1/(1+(max(0,AP_lift)/.30)^4),.15,1). Hybrid deviation is bounded by SD(anchor)*tanh(delta/SD(anchor)). The original NDVI budget floor is retained.

The new branch is a pooled CatBoost classifier: 350 trees, depth 4, learning rate .035, L2 15, seed 1201. Its physical inputs are raw NDVI; 12 compact optical measurements; three historical height features; nine crown-mixture indices; 42 point/contrast optical trajectory summaries from 2020–2026 (slope, recent change, older change); and 20 late-2026 point/local-contrast indices. It also uses standardized local coordinates and three local/source estate-role indicators. Each estate's scaling/clipping fits its available training rows only. Estate normalization gives each estate equal total balanced-class weight. Middle is excluded from branch fitting. CatBoost writes no training files.

The new branch is matched to the previous branch's mean and SD on current training covariates. These fitted-score scale references are not OOF meta-targets or calibrated probabilities. An OOF branch-scale alternative was tested separately without a compelling balanced gain. The final convex-mixture weight uses the shared, label-free saturation rule:

`w = 0.5 * sigmoid((SD(NDVI in all current L) - 0.02) / 0.004)`

Low NDVI dynamic range limits nonlinear influence in saturated canopy. This rule was motivated by L diagnostics and fixed before its V call. It does not assign lower trust to any estate. Every outer fold refits the NDVI SD, transforms, profile choice and confidence. Full-L values are:

| estate | ndvi_sd_all_L | physical_blend | mean_height |
| --- | --- | --- | --- |
| AirHitam | 0.015506 | 0.122675 | 8.975308 |
| Palong | 0.033760 | 0.484464 | 8.086420 |
| Serting | 0.025861 | 0.406158 | 0.691358 |

The final step reapplies the inherited physical NDVI floor **after** blending. Binary training NDVI mean/SD defines z. A smooth transition `clip((-z-2.5+.35)/.7,0,1)` raises scores toward the inherited NDVI/coordinate core, quantile-matched to current mixed training scores and capped near their 75th percentile. This protects extreme low-NDVI targets where trees cannot extrapolate. The saturation rule is an inference about spectral regime, not measured stand age. No target rows are dropped or reordered.

Scores depend only on supplied L/source labels and permitted covariates. No fitted scores or training labels are embedded in submission or datasets. Inference reads five tables through ctx, remains CPU-only and offline, and writes only scratch. A subprocess copies the base sklearn wheel's OpenMP library into scratch so LightGBM resolves it in the isolated runtime. Requirements pin lightgbm==4.7.0, catboost==1.2.8 and threadpoolctl==3.8.0.

## Data, coverage and new covariates

| estate | labelled_blocks | unlabelled_blocks | intersect_blocks | n | distance_min | distance_median | distance_p90 | distance_max | ndvi_L_sd | ndvi_U_sd | ndvi_L_min | ndvi_U_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AirHitam | 33 | 37 | 0 | 1334 | 7.325169 | 32.117493 | 83.409931 | 173.901645 | 0.015506 | 0.026156 | 0.762086 | 0.643026 |
| Palong | 19 | 28 | 0 | 1684 | 5.796542 | 31.511079 | 72.396945 | 106.894274 | 0.034354 | 0.030638 | 0.448642 | 0.590355 |
| Serting | 9 | 20 | 0 | 1326 | 6.976723 | 30.915119 | 69.633026 | 104.229057 | 0.025164 | 0.027122 | 0.684935 | 0.677844 |

L and U share zero original 80 m blocks. Median U-to-scored-L distance is about 31–32 m; the farthest AirHitam target is 174 m away. AirHitam U NDVI reaches .643, versus L minimum .762. Its much wider target tail makes extrapolation safety essential. Binary prevalence is 5.44%, 7.91% and 9.12%.

All nine inherited tables and their manifests were inspected before extraction. Four new exact-key, label-free tables were added:

| Table | New mechanism and preprocessing | Shape |
| --- | --- | --- |
| sar_native | Native ALOS power/decomposition moments, linear component fractions and temporal change. Reproject WGS84 to each native CRS. Power becomes dB; Yamaguchi is already dB, so negative values are retained. ROI support uses finite positive sigma0 and finite decomposition. 3×3/5×5 moments and 3×3-minus-9×9 contrasts; all sampled support is complete. No single-estate T3 branch. | 7220×273 |
| pigment | Matched April–August 2025/2026 pigment and red-edge shape: CIred, MTCI, TCARI, REIP fraction and other indices. Common 20 m grid; 10 m bands average before combination with native 20 m bands. Point, 40 m contrast, IQR and annual change. | 7220×147 |
| recent_optical | Early April15–July15, late August15–November15, latest September15–November25 2026. Ten indices; point, 40 m contrast, p75, 20 m SD, count and within-year change. CloudScore+ .65/SCL4–7 with same-window fallback. Final branch uses only late point/contrast (20 columns). | 7220×206 |
| sentinel1 | Independent C-band IW VV/VH, ascending/descending separated, early/late 2025/2026 median, contrast, SD and changes. Input already dB; linear conversion only for RVI/span. Incidence 30–46° and edge-backscatter masks. No balanced incremental gain. | 7220×221 |

Each directory contains the full acquisition/formula/masking MANIFEST and actual extraction script. Raw extraction shards remain under report/provenance. All 13 tables total **81.60 MiB**, below the 128 MiB carry-forward limit. Every table has 7,220 exact original keys, zero duplicate keys, NaNs, forbidden names or symlinks. Runtime needs triage_v12, dino_sar, gee_quality, temporal_optical and recent_optical. V5 staging also included unused pigment; the exact original stage/hash is preserved rather than obtaining a new noise realization for cosmetic packaging changes.

Acquisitions through November 2026 are retrospective, not June-time forecasts. Label acquisition dates were not supplied, so prospective temporal independence is unproved. Native 20 m red-edge/SWIR bands retain 20 m information when sampled at 10 m. Adjacent 9 m palms share pixels; no crown resolution or physical superresolution is claimed. Historic height, AlphaEarth and wide DINO patches may encode management and geography.

## Multi-hypothesis research campaign

The campaign tested direct classifiers/rankers, tabular foundation models, joint multi-task and ordinal learning, graphs, ranking objectives and new sensing evidence. Complete adaptive results are in summary.csv and immutable OOF arrays. The following table includes selected and rejected mechanisms. Composite is always an equal-estate mean. Per-estate paired deltas versus incumbent and coordinates for each listed experiment are in experimental_paired_deltas.csv.

| model | AirHitam | Palong | Serting | composite | delta_incumbent | delta_coords |
| --- | --- | --- | --- | --- | --- | --- |
| incumbent | 0.099725 | 0.385871 | 0.238740 | 0.241445 | 0.000000 | 0.223195 |
| coords | 0.014552 | 0.052799 | -0.012599 | 0.018251 | -0.223195 | 0.000000 |
| previous | 0.131309 | 0.388343 | 0.284558 | 0.268070 | 0.026624 | 0.249819 |
| cat_temporal_s1 | 0.042894 | 0.371162 | 0.341856 | 0.251971 | 0.010526 | 0.233720 |
| rank_temporal_s1 | 0.033639 | 0.259233 | 0.168771 | 0.153881 | -0.087565 | 0.135630 |
| svm_g1_s1 | 0.030438 | 0.364196 | 0.251556 | 0.215397 | -0.026049 | 0.197146 |
| krr_g1_s1 | 0.052627 | 0.406192 | 0.311868 | 0.256895 | 0.015450 | 0.238645 |
| joint_quantile_temporal | 0.092288 | 0.474229 | 0.198261 | 0.254926 | 0.013481 | 0.236676 |
| joint_ap_g1.0 | 0.052178 | 0.342711 | 0.160772 | 0.185221 | -0.056225 | 0.166970 |
| ordinal_m1.0_t0.25 | 0.091170 | 0.477524 | 0.237498 | 0.268730 | 0.027285 | 0.250480 |
| multinomial_m1.0_t0.25 | 0.096271 | 0.446644 | 0.242976 | 0.261964 | 0.020518 | 0.243713 |
| healthy_rbf_w3 | 0.066269 | 0.412870 | 0.249516 | 0.242885 | 0.001440 | 0.224634 |
| qda_12_0.3 | 0.029205 | 0.232812 | 0.161501 | 0.141173 | -0.100273 | 0.122922 |
| graph_propagate_s1_g0 | 0.007749 | 0.232524 | 0.125806 | 0.122026 | -0.119419 | 0.103775 |
| graph_lapridge_s0.1_g0 | 0.094920 | 0.395626 | 0.185084 | 0.225210 | -0.016236 | 0.206959 |
| sar_pca_w0.1 | 0.094038 | 0.406479 | 0.210167 | 0.236895 | -0.004551 | 0.218644 |
| s1_compact_w0.1 | 0.093625 | 0.414283 | 0.248787 | 0.252232 | 0.010786 | 0.233981 |
| pigment_pigment_w0.3 | 0.081989 | 0.390613 | 0.259546 | 0.244049 | 0.002604 | 0.225798 |
| recent_optical_cat_compact | 0.058916 | 0.420588 | 0.395205 | 0.291570 | 0.050124 | 0.273319 |
| tabicl_temporal_s1 | 0.033023 | 0.441872 | 0.265671 | 0.246856 | 0.005410 | 0.228605 |
| tabicl_engineered_temporal_s1 | 0.038649 | 0.498187 | 0.260272 | 0.265703 | 0.024257 | 0.247452 |
| adaptive_boost_soft | 0.094942 | 0.458725 | 0.350834 | 0.301500 | 0.060055 | 0.283249 |
| ensemble_boost_w0.25 | 0.127323 | 0.415055 | 0.294466 | 0.278948 | 0.037503 | 0.260697 |
| ensemble_recent_compact_w0.5 | 0.105162 | 0.468855 | 0.374452 | 0.316157 | 0.074711 | 0.297906 |
| honest_ensemble_w0.5 | 0.100723 | 0.473662 | 0.376393 | 0.316926 | 0.075480 | 0.298675 |
| safe_spectral_sat0 | 0.104349 | 0.467856 | 0.369548 | 0.313918 | 0.072472 | 0.295667 |
| safe_spectral_sat1 | 0.129155 | 0.468494 | 0.315715 | 0.304455 | 0.063009 | 0.286204 |

Direct CatBoost, LightGBM, ExtraTrees, SVM and kernel ridge often improve Palong/Serting but lose AirHitam. YetiRank optimizes within-estate order but underperforms the logistic/ridge approaches. Shared/local linear, spline, polynomial and quantile-normalized models mostly help Palong. Smooth-AP, log-AP and pairwise objectives do not give balanced held-out gains; their analytic gradients were checked numerically (errors below 3e−8). Focal, partial-negative, class-weight and whole-block-weight alternatives offer small inconsistent benefits.

Middle-aware ordinal and multinomial models add canopy-condition information but chiefly improve Palong. Middle is not assumed to be a verified disease stage. No pseudo-labels or same-block spatial-neighbor targets were used. Harmonic feature-graph propagation, graph-regularized logistic models, healthy-manifold residuals and shrinkage LDA/QDA fail balanced gains. Graphs can see all tree covariates, but never U labels.

TabICLv2 was tested on a T4 with four/eight estimators, source pooling on/off and compact, temporal, engineered and physical representations: 150 outer fits. The best engineered temporal pooled setup has composite .265703, Palong .498187 and AirHitam .038649. It did not justify V evaluation or CPU distillation. Official checkpoint name, HF commit/LFS hash, input hashes, remote versions and OOF outputs are recorded. Two jobs completed; GPU was explicitly stopped at 649.462 wall seconds. No GPU model or weights are required at inference.

Joint semiparametric backfitting of shared physical trees and local ridge effects is a distinct objective. Soft inner-profile selection reaches L .301500 but V .175634, with Palong −.030997. It was rejected despite repeated L gains. No per-estate V adjustments were used to conceal that transfer failure. New ALOS, Sentinel-1 and pigment features likewise fail conditional gains despite plausible mechanisms. Replacing existing optical features with wider correlated lists frequently worsens variance and collinearity.

Late optical evidence supplies the strongest new common signal. The final model retains source-regularized information and adds a substantial physical branch where spectral dynamic range supports it. Later OOF scale calibration, three-way spectral mixtures, larger blends and new semiparametric covariates raise some local maxima but do not provide a compelling balanced, tail-safe successor. V5 was retained on diminishing returns, with ten V queries unused.

## Spatial validation and uncertainty

Official GroupKFold(5) assigns all L rows using the original 80 m grid, then excludes Middle only for metrics. Origins and mean latitude come from L union U, matching the CLI. Repeated seeds 401–405 shuffle whole original blocks into five cyclically balanced groups without consulting outcomes. These are sensitivity analyses on reused labels, not independent replication.

Coarse 160 m blocks and geographic regions accompany 80 m and 160 m nearest-tree buffers. Final geographic regions assign quadrants from original block centres, preserving every 80 m block. An initial tree-median quadrant implementation sliced some blocks; the audit caught it. Those outputs are archived in legacy_region_cut_blocks, excluded from final metrics and rerun. All final protocols have zero original-block intersection. Adjacent held-out blocks can still be only about 9 m apart. Wide-footprint feature overlap can inflate local CV without direct label leakage; buffers/coarse holds mitigate but do not prove disease causality.

The paired bootstrap makes 3,000 draws of whole original blocks with replacement, independently within each estate. Candidate and reference use identical sampled rows. It computes AP differences per estate and averages the three differences. Predictions stay fixed: fitting, profile selection and adaptive experiment selection are not repeated. Intervals are therefore conditional and optimistic for confirmatory inference. AirHitam/Serting individual intervals cross zero; Palong's L interval versus incumbent excludes zero.

| reference | estate | delta | lo95 | hi95 | p_positive | blocks |
| --- | --- | --- | --- | --- | --- | --- |
| incumbent | AirHitam | 0.029430 | -0.008423 | 0.070438 | 0.928000 | 33 |
| incumbent | Palong | 0.082623 | 0.010210 | 0.165622 | 0.985667 | 19 |
| incumbent | Serting | 0.076975 | -0.024169 | 0.165507 | 0.897667 | 9 |
| incumbent | composite | 0.063009 | 0.016445 | 0.101268 | 0.996000 | 61 |
| coords | AirHitam | 0.114603 | -0.007724 | 0.249001 | 0.961333 | 33 |
| coords | Palong | 0.415694 | 0.206606 | 0.541223 | 1.000000 | 19 |
| coords | Serting | 0.328314 | 0.146371 | 0.562706 | 1.000000 | 9 |
| coords | composite | 0.286204 | 0.179334 | 0.384835 | 1.000000 | 61 |
| previous | AirHitam | -0.002154 | -0.012895 | 0.011619 | 0.383000 | 33 |
| previous | Palong | 0.080151 | 0.003229 | 0.163896 | 0.979000 | 19 |
| previous | Serting | 0.031157 | -0.030339 | 0.059108 | 0.896000 | 9 |
| previous | composite | 0.036385 | 0.004059 | 0.065907 | 0.986333 | 61 |

Repeated whole-block differences:

| reference | estate | n | mean | sd | min | max | wins |
| --- | --- | --- | --- | --- | --- | --- | --- |
| incumbent | AirHitam | 5 | 0.029412 | 0.013126 | 0.015540 | 0.048371 | 5 |
| incumbent | Palong | 5 | 0.087857 | 0.009502 | 0.074671 | 0.096565 | 5 |
| incumbent | Serting | 5 | 0.075582 | 0.039601 | 0.025676 | 0.130617 | 5 |
| incumbent | composite | 5 | 0.064284 | 0.017176 | 0.045927 | 0.091240 | 5 |
| coords | AirHitam | 5 | 0.077083 | 0.016784 | 0.059296 | 0.097192 | 5 |
| coords | Palong | 5 | 0.414849 | 0.029052 | 0.368132 | 0.443372 | 5 |
| coords | Serting | 5 | 0.301493 | 0.060209 | 0.201027 | 0.361322 | 5 |
| coords | composite | 5 | 0.264475 | 0.031481 | 0.209485 | 0.285915 | 5 |
| previous | AirHitam | 5 | 0.003679 | 0.003603 | -0.002502 | 0.006764 | 4 |
| previous | Palong | 5 | 0.052443 | 0.014407 | 0.027268 | 0.061919 | 5 |
| previous | Serting | 5 | 0.028092 | 0.025895 | 0.001546 | 0.065473 | 5 |
| previous | composite | 5 | 0.028071 | 0.011993 | 0.015575 | 0.043691 | 5 |

Coarse and far-field results:

| protocol | name | AirHitam | Palong | Serting | composite |
| --- | --- | --- | --- | --- | --- |
| block160 | coords | 0.006423 | 0.017507 | -0.009299 | 0.004877 |
| block160 | incumbent | 0.032889 | 0.366260 | 0.243474 | 0.214208 |
| block160 | previous | 0.057961 | 0.391197 | 0.293726 | 0.247628 |
| block160 | safe_spectral_sat0 | 0.043239 | 0.418954 | 0.379127 | 0.280440 |
| block160 | safe_spectral_sat1 | 0.051627 | 0.417568 | 0.321953 | 0.263716 |
| buffer160 | coords | -0.007369 | 0.013343 | -0.015463 | -0.003163 |
| buffer160 | incumbent | 0.029301 | 0.051345 | 0.092663 | 0.057769 |
| buffer160 | previous | 0.025313 | 0.058740 | 0.109448 | 0.064500 |
| buffer160 | safe_spectral_sat0 | 0.034326 | 0.129184 | 0.129233 | 0.097581 |
| buffer160 | safe_spectral_sat1 | 0.027532 | 0.117354 | 0.123314 | 0.089400 |
| buffer80 | coords | -0.005402 | 0.056494 | 0.015922 | 0.022338 |
| buffer80 | incumbent | 0.019805 | 0.251141 | 0.116975 | 0.129307 |
| buffer80 | previous | 0.028893 | 0.313927 | 0.169484 | 0.170768 |
| buffer80 | safe_spectral_sat0 | 0.036313 | 0.347997 | 0.240559 | 0.208290 |
| buffer80 | safe_spectral_sat1 | 0.030931 | 0.350360 | 0.224524 | 0.201938 |
| region | coords | -0.006416 | 0.053873 | 0.012224 | 0.019893 |
| region | incumbent | 0.072018 | 0.398699 | 0.130249 | 0.200322 |
| region | previous | 0.087273 | 0.420005 | 0.200264 | 0.235847 |
| region | safe_spectral_sat0 | 0.096141 | 0.534807 | 0.241646 | 0.290865 |
| region | safe_spectral_sat1 | 0.091379 | 0.539379 | 0.195931 | 0.275563 |

Wide buffers reduce both absolute performance and training positives. spatial_audit.csv records fold counts, positives and separation. There are only nine Serting L blocks. The coordinates-only baseline is much weaker than the physical hybrid, supporting covariate information beyond pure location. It does not rule out management confounding or establish pathogen specificity.

## Noisy V evidence and selection

Practical selection gates were written before valid V calls: composite delta at least .01, two estate deltas at least .005, and no estate below −.005 on V; local multi-estate gains, no estate loss over .01, and repeated/coarse controls. These are operational screening thresholds, not hypothesis tests. No per-estate V coordinate ascent was performed.

| Query | Candidate | Noisy composite | Delta incumbent | Decision |
| --- | --- | --- | --- | --- |
| 1 | Previous package, empty feature stage | — | — | Failed; cp encountered __pycache__, staging corrected |
| 2 | Exact previous oof_skill | .195107 | +.016753 | Reference; Palong −.002850 |
| 3 | Adaptive joint boosting | .175634 | −.002719 | Reject; Palong −.030997 |
| 4 | Fixed 50% late optical hybrid | .199137 | +.020783 | Initially viable; tail audit rejects unsafe version |
| 5 | Saturation profile + final physical floor | .206261 | +.027908 | Frozen nominee; AirHitam/Serting gains, Palong −.001381 |

V5 content SHA256 is 79a2035116e5c8c0df7fe7a922ff5779ff59d2e0c40040cd2843132a91f20faf. Submission matches the immutable package and shared stage. V4→V5 point increase .007124 is near the cached-noise scale; independent L operational/tail evidence also motivated selection. There is no all-estate V noninferiority claim. The V3 descriptive note quoted repeat401 incumbent AirHitam approximately .0513; the authoritative computed value is .04851. This clerical note error did not alter metrics or selection.

## Feature signs and errors

Marginal Cohen d for raw NDVI is −.217/−.426/−.440, and for NDRE1_contrast35 −.429/−.821/−.771. Relative red-edge condition is consistently associated with disease labels. In contrast, log_green_red is +.438/−.155/−.104 and height_mean6 +.162/−.273/−.417, showing estate-dependent color/stand confounding. Source normalization does not eliminate it.

Anchor conditional weights:

| feature | AirHitam | Palong | Serting |
| --- | --- | --- | --- |
| NDRE1_contrast35 | -0.566518 | -0.583065 | -0.420006 |
| NDVI_contrast35 | -0.237650 | -0.587976 | -0.720171 |
| log_green_red | 0.912930 | 1.324290 | 0.984535 |
| qNDRE | -0.141656 | -0.264557 | -0.348065 |
| qNDVI | 0.050219 | -0.381125 | -0.452572 |
| raw_NDVI | -0.356979 | -0.978579 | -1.130362 |

AirHitam's conditional qNDVI coefficient can invert its marginal association because indices are collinear. Core NDVI and local red-edge contrasts remain negative. A positive conditional color response despite a negative marginal association is another collinearity example, not a shared causal physiological interpretation.

Mean CatBoost logit response when one feature is replaced from its local p10 to p90, holding other covariates fixed on full training palms (descriptive, not causal):

| feature | AirHitam | Palong | Serting |
| --- | --- | --- | --- |
| late_c_CIred | -0.235022 | -0.240100 | -0.217349 |
| late_c_NDMI | -0.194816 | -0.273419 | -0.257678 |
| late_c_NDRE | -0.045194 | -0.069922 | -0.041349 |
| log_green_red | 0.831162 | 0.769039 | 0.816994 |
| raw_NDVI | -0.906556 | -0.901530 | -0.984666 |

Late CIred, NDMI and NDRE contrasts have consistent negative conditional directions. Important tree inputs include raw NDVI, ndre_contrast, deblur_GRVI, NDVI_contrast and late CIred. Coordinates also contribute. Feature importance and conditional perturbations do not uniquely identify disease under correlated covariates. Full values are in tree_conditional_effects.csv, anchor_conditional_weights.csv, marginals.csv and new_covariate_marginals.csv.

Inspection overhead at 25% binary budget:

| estate | recall | inspections | found | false_inspections | false_per_found |
| --- | --- | --- | --- | --- | --- |
| AirHitam | 0.500000 | 294.250000 | 32.000000 | 262.250000 | 8.195312 |
| Palong | 0.809524 | 199.000000 | 51.000000 | 148.000000 | 2.901961 |
| Serting | 0.740741 | 148.000000 | 40.000000 | 108.000000 | 2.700000 |

Aerial screening should route inspection, not replace the downstream on-site system or field confirmation. error_by_block.csv and labelled_errors.parquet localize OOF misses without sealed outcomes.

## Tail safety and execution contract

Before final protection, only 56/98 extreme AirHitam U trees (z<−3 NDVI SD) stayed in the top quarter. Final protection retains 98/98 and 128/132 below −2.5 SD. Full-U Spearman(score,−NDVI) is .461715/.318766/.590048. This is a physical plausibility check, not additional disease validation: low NDVI can also reflect clearing or other stresses, and U outcomes remain unknown.

Fresh one/four-CPU predictions agree exactly. Target permutation maximum difference is 1.11e−16. All 4,344 outputs are finite float64 and aligned, including unmarked Middle. Observed one-CPU full-estate calls are about 9–10 seconds; final CLI selfcheck passes in 29.57 seconds and official CV passes. Packaged versus research predictions match exactly on one outer fold per estate. runtime_contract.json, final_selfcheck.txt, final_cv.txt, package_equivalence.json, import_audit.json and dataset_audit.json are the evidence.

Inherited triage_v12 has incomplete older compact/canopy raw rebuild provenance: its consolidation script references compact_triage, highres_canopy and crown_mixture inputs that were not carried forward. The exact feature table and per-fit training are self-contained, but a full raw rebuild remains unproved. The new tables do not erase that limitation. Byte-identical future GPU reproduction is also not promised. Scientific caches, scores and metrics live outside datasets; submission does not access data, rasters, prior, report or network during inference.

## Primary literature and documentation

- Qu et al., [TabICLv2](https://arxiv.org/abs/2602.11139), [official implementation](https://github.com/soda-inria/tabicl). Motivation for in-context tabular learning, not evidence of remote-sensing performance here.
- [CatBoost classification objectives](https://catboost.ai/en/docs/concepts/loss-functions-classification), [ranking objectives](https://catboost.ai/docs/en/concepts/loss-functions-ranking.md), and [EBM documentation](https://interpret.ml/docs/ebm.html) describe tested families.
- Roberts et al., [Cross-validation strategies for structured data](https://doi.org/10.1111/ecog.02881), motivates separation of dependent spatial units. The exact 80 m grid and metric are supplied by the user.
- Belkin et al., [Manifold Regularization](https://jmlr.org/papers/v7/belkin06a.html), motivates graph penalties. These negative implementations do not rule out all graph methods.
- [Sentinel-2 SR](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED), [CloudScore+](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED), and [Sentinel-1 GRD](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S1_GRD) document sensor units, preprocessing and support. No extra +1000 SR offset was added.
- [Chlorophyll-sensitive remote sensing](https://doi.org/10.1016/S0034-4257(02)00018-4) motivates pigment indices; the separate [Ganoderma seedling SVM study](https://doi.org/10.3390/rs12233920) motivates optical screening. Neither establishes palm-specific disease etiology or estate deployment validity here.

The web search tool returned HTTP500. Official/primary pages were retrieved directly and archived under literature, with HTTP statuses in sources.json/literature_retrieval.txt. Some publisher pages return 403; inaccessible contents were not used to assert implementation facts.

## Decision and next evidence

Retain exact V5 after orthogonal diminishing returns. It has two material noisy-V estate gains, all-estate official-L gains, a positive conditional composite block interval and restored AirHitam tails. Prospective whole-block inspection, inspection costs, stand-management history and independent positives are the next evidence. More adaptive V calls cannot prove Palong noninferiority. Threshold tuning cannot fix AirHitam's 50% recall at a 25% budget.

Artifact map: HANDOFF.md; research/reproduce.sh; summary.csv; experimental_paired_deltas.csv; paired_metrics.csv; results/; block_bootstrap.csv; repeated_summary.csv; coarse_summary.csv; selection*.json; v02/v03/v04/v05 JSON; figures/; provenance/; runtime, dataset and import audits.
