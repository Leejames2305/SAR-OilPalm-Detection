# Oil-palm screening: honest anchor confidence under spatial transfer

Session 261201-s004-open, Epoch2. Final research nominee. All three estates' labels are verified and equally trusted. Supplied incumbent remains unchanged; current submission checkpoint is the exact V2 OOF-AP confidence model.

## Current result and decision

V2 noisy composite lift .1996515, delta incumbent+.0212982, delta coordinates+.1583497. AirHitam .1020254 (+.0299543), Palong .3080188 (+.0025939), Serting .1889103 (+.0313465). All estate point gains are positive; noiseSD.005 and adaptive validation prevent a noninferiority/significance claim. This is a research nominee, not established disease diagnosis or deployment readiness.

Official80m L lift A/P/S .131309/.388343/.284558, composite .268070 (+.026624 incumbent).5000 fixed-OOF whole-block bootstrap composite interval[+.001881,+.051055], estate intervals cross zero. The interval omits selection and refitting. Ten repeated whole-block assignments improve every estate; mean composite delta is recorded in the consolidated table below. Coarse/region gains survive, but160m-buffer composite gain is only+.006469 and AirHitam decreases-.003967. All scored Middle rows are excluded only for metrics, never removed from prediction output.

## Hypotheses and unified model

The main lead is previous-session in-sample anchor enrichment optimism. Honest confidence is computed inside each current training sample, using3fold GroupKFold on original80m blocks. Each inner ridge refits normalization/PCA/source prior. Inner predictions are matched in location/scale using all current training covariates without held-out inner labels. OOF AP minus current training prevalence estimates anchor skill. Shared w=clip(1/(1+(max(0,AP_lift)/.30)^4),.15,1). No estate-specific V hyperparameter grid.

Original ridge anchor and selected shallow-LightGBM/ridge hybrid are inherited common architectures. Three-fold original-block CV chooses one compact existing profile with.005 alternative penalty; historical median canopy<2m gates low-canopy templates. Hybrid training scores match anchor mean/SD, then final anchor deviation is w*SD(anchor)*tanh((hybrid-anchor)/SD(anchor)). Inherited NDVI budgetfloor tail guard is unchanged. Source estates define optical coefficient shrinkage and train the shared nonlinear branch; labels equally trusted. Every outer fold reselects and recomputes confidence from training only.

Full-L OOF AP A/P/S .044740/.414673/.179161 leads weights .999506/.215036/.887153. Previous training enrichment weights~.795/.383/.521. Honest confidence therefore protects high-skill Palong more and frees weak-anchor AirHitam and Serting. This mechanistic pattern was identified on L; V is an external noisy check, not a per-estate tuning target.

## Scientific directions

1. Confidence estimators/geometry: in-sample enrichment control, OOF enrichment, OOF AP, uncertainty-weighted radii, rank-tail protection, honest quantile matching, low-skill radius relaxation, repeated-block confidence and uncertainty shrinkage. Higher L alone does not qualify a candidate. Protocol and candidate choices retained in source/logs.
2. Independent multispectral patch representation: frozen Satlas Sentinel2_SwinT_SI_MS on two matched-season7x7 native10m chips (70m). Official normalization usesTCI RGB/255 and6MS bands/8160. Frozen backbone4-scale meanpool1440dims/date; covariate-only PCA48 each for2025,2026,change. No target labels uploaded. SAR RGB-DINO/Presto/native neural sweeps already tried in prior sessions were not repeated. Train-only8PC ridge offsets with/without optical nuisance removal underperform balanced parent, so no V query.
3. New terrain/management covariates: CopernicusGLO30 projected terrain and2023/2026 DynamicWorld mean probabilities/change.2020 coverage almost absent, excluded entirely. Compact OOF residual loss with nuisance projections and source-pool controls fails AirHitam; no V query.
4. Small-sample collinearity and reliability: freeze anchor, constrain compact source-consistent optical/temporal/canopy directions, or weight training observations by cloud/quality/composite disagreement. No balanced gain. Comparisons of pure optical ridge without coordinates against original spatial anchor expose geographic dependence.

## Validation discipline

No random-tree folds or sealed labels/split assignments accessed. Exact original80m blocks anchored to all L∪U coordinates. Repeats shuffle whole blocks; coarse160m groups preserve80m membership; buffered folds remove training trees within160m of validation covariates. Quadrants assign original blocks by block-centroid median, so whole blocks remain disjoint. Region definition differs slightly from previous-session quadrant boundaries, and values must not be compared across reports as identical protocols.

Coordinate-only comparator is distance-weighted15NN on training-standardized Long/Lat. AP is sklearn average_precision_score; prevalence subtraction and unweighted mean estate lift. Recall budgets include fractional cutoff ties. Fixed-OOF bootstrap uses independent whole-block multinomial draws within each estate, paired weights across models, seed26120104; selection/refit uncertainty omitted. Repeated splits reuse the same labels. No confidence claim uses pseudo-independent tree resampling.

## Evidence and known limitations

Experiments.csv/summary.csv and paired_metrics.csv are generated from OOF arrays. Three V queries completed, twelve intentionally unused: enrichment .190804; AP confidence .199651; asymmetric .193432. Frozen decision before firstV requires composite delta>=.01,2estate deltas>=.005,no estate below-.005 and replacement margin.003; V2 retained. Noise makes narrow differences uncertain. Full referee tools do not expose V block-bootstrap or top-budget diagnostics; none are invented.

Historical canopy proxy is not measured current stand age. AirHitam L NDVI SD.01551 versusU.02616 indicates extrapolation; inherited low-NDVI safety is retained. Broad contextual footprints may overlap adjacent80m blocks: inherited DINO103m, optical backgrounds80m, terrain300m; buffers/coarse holdouts are necessary and cannot prove covariate independence. Global crown-mixture inversion and label-free PC compression are transductive covariates. All acquisitions are retrospective through2026; no prospective forecasting claim.

Inherited triage_v12 has incomplete older raw compact/canopy rebuild provenance. Runtime table is self-contained, but complete raw rebuild remains unproved; this session adds fully described extraction scripts/manifests for new tables and preserves input/encoder hashes. GPU output retrieval initially requested a directory, then oversize archive; compact archive recovered successful extraction without retraining. VM explicitly stopped, total353.342GPU wall seconds.

## Primary literature and source documentation

- Bastani et al., [SatlasPretrain](https://openaccess.thecvf.com/content/ICCV2023/html/Bastani_SatlasPretrain_A_Large-Scale_Dataset_for_Remote_Sensing_Image_Understanding_ICCV_2023_paper.html), ICCV2023; [official model package](https://github.com/allenai/satlaspretrain_models), [normalization](https://github.com/allenai/satlas/blob/main/Normalization.md). Foundation features are contextual, not validated disease signatures.
- [Sentinel-2 harmonized SR](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED), [CloudScore+](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED), [DynamicWorld](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1), [Copernicus DEM](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_DEM_GLO30) document sensor scales/support. No extra+1000 harmonization offset is added.
- Roberts et al., [Cross-validation strategies for structured data](https://doi.org/10.1111/ecog.02881), Ecography2017, supports spatial separation; exact task blocks are user supplied.
- Belkin et al., [Manifold Regularization](https://jmlr.org/papers/v7/belkin06a.html), JMLR2006, motivates graph methods already tested in prior sessions; no redundant graph sweep here.
- [Early Detection of Ganoderma in Oil Palm Seedlings Using Support Vector Machines](https://doi.org/10.3390/rs12233920) motivates optical sensitivity but does not establish10m estate-level triage performance or identify etiology from these screening labels.

Web search/open tool returned server500; primary documentation was retrieved directly with requests and archived under report/literature with HTTP statuses where available. Do not equate a cited mechanism with validation on these estates.


## Consolidated experimental results

Official80m GroupKFold, lift(AP−prevalence). All point estimates are on L; adaptive experiment selection makes maxima optimistic. The complete table is summary.csv.

| name | AirHitam | Palong | Serting | composite | delta_incumbent | delta_coords |
| --- | --- | --- | --- | --- | --- | --- |
| incumbent | 0.099725 | 0.385871 | 0.238740 | 0.241445 | 0.000000 | 0.223195 |
| coords | 0.014552 | 0.052799 | -0.012599 | 0.018251 | -0.223195 | 0.000000 |
| s002 | 0.122454 | 0.399729 | 0.347794 | 0.289992 | 0.048547 | 0.271741 |
| s003 | 0.129066 | 0.395063 | 0.279837 | 0.267988 | 0.026543 | 0.249738 |
| oof_enrichment | 0.131127 | 0.397911 | 0.289189 | 0.272742 | 0.031297 | 0.254492 |
| oof_skill | 0.131309 | 0.388343 | 0.284558 | 0.268070 | 0.026624 | 0.249819 |
| rank_asymmetric | 0.131127 | 0.416885 | 0.284396 | 0.277469 | 0.036024 | 0.259219 |
| skill_radius | 0.126027 | 0.388774 | 0.287677 | 0.267493 | 0.026047 | 0.249242 |
| skill_rank | 0.126806 | 0.395555 | 0.326246 | 0.282869 | 0.041424 | 0.264618 |
| repeated_ap | 0.131307 | 0.392355 | 0.283581 | 0.269081 | 0.027635 | 0.250830 |
| repeated_se | 0.131127 | 0.392357 | 0.284965 | 0.269483 | 0.028038 | 0.251232 |
| five_se | 0.131127 | 0.394752 | 0.279171 | 0.268350 | 0.026905 | 0.250099 |
| continuous_cap | 0.131082 | 0.398280 | 0.286378 | 0.271914 | 0.030468 | 0.253663 |
| regime_radius | 0.131309 | 0.388343 | 0.288197 | 0.269283 | 0.027837 | 0.251032 |
| regime_linear | 0.131309 | 0.388343 | 0.289262 | 0.269638 | 0.028192 | 0.251387 |
| env_compact | 0.073319 | 0.400432 | 0.235037 | 0.236263 | -0.005183 | 0.218012 |
| env_management | 0.093741 | 0.407914 | 0.192785 | 0.231480 | -0.009965 | 0.213229 |
| env_terrain | 0.074081 | 0.388084 | 0.254798 | 0.238988 | -0.002458 | 0.220737 |
| env_compact_pool | 0.089311 | 0.391801 | 0.192185 | 0.224432 | -0.017013 | 0.206182 |
| satlas2026 | 0.118136 | 0.381723 | 0.206027 | 0.235295 | -0.006150 | 0.217044 |
| satlas_change | 0.095144 | 0.383381 | 0.219446 | 0.232657 | -0.008788 | 0.214406 |
| satlas_oof | 0.142661 | 0.398123 | 0.266518 | 0.269101 | 0.027655 | 0.250850 |
| satlas_conditioned_oof | 0.122266 | 0.399838 | 0.265889 | 0.262664 | 0.021219 | 0.244413 |
| satlas_raw_patch_control | 0.112296 | 0.404950 | 0.277771 | 0.265006 | 0.023560 | 0.246755 |
| compact_optical_direction | 0.129386 | 0.395485 | 0.292647 | 0.272506 | 0.031060 | 0.254255 |
| compact_temporal_direction | 0.127107 | 0.398790 | 0.292266 | 0.272721 | 0.031275 | 0.254470 |
| observation_cloud | 0.093816 | 0.380021 | 0.235915 | 0.236584 | -0.004862 | 0.218333 |
| observation_sampling | 0.094006 | 0.383185 | 0.237967 | 0.238386 | -0.003060 | 0.220135 |
| optical_no_coordinates | 0.059882 | 0.182867 | 0.296433 | 0.179727 | -0.061718 | 0.161476 |
| optical_blend_skill | 0.115292 | 0.365704 | 0.291581 | 0.257526 | 0.016080 | 0.239275 |

## Paired block uncertainty

| reference | estate | delta | lo95 | hi95 | fraction_positive | blocks | valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| incumbent | AirHitam | 0.031584 | -0.003577 | 0.061329 | 0.960200 | 33 | 5000 |
| incumbent | Palong | 0.002471 | -0.014158 | 0.019367 | 0.614400 | 19 | 5000 |
| incumbent | Serting | 0.045818 | -0.009652 | 0.115947 | 0.897400 | 9 | 5000 |
| incumbent | composite | 0.026624 | 0.001881 | 0.051055 | 0.984600 | 61 | 5000 |
| coords | AirHitam | 0.116757 | -0.001607 | 0.243637 | 0.972200 | 33 | 5000 |
| coords | Palong | 0.335543 | 0.137145 | 0.449746 | 0.998400 | 19 | 5000 |
| coords | Serting | 0.297157 | 0.134993 | 0.523133 | 1.000000 | 9 | 5000 |
| coords | composite | 0.249819 | 0.153770 | 0.342232 | 1.000000 | 61 | 5000 |
| s003 | AirHitam | 0.002243 | -0.003195 | 0.006581 | 0.720000 | 33 | 5000 |
| s003 | Palong | -0.006720 | -0.022817 | 0.001462 | 0.065000 | 19 | 5000 |
| s003 | Serting | 0.004721 | -0.015988 | 0.024222 | 0.607600 | 9 | 5000 |
| s003 | composite | 0.000081 | -0.009363 | 0.006663 | 0.376800 | 61 | 5000 |

## Coarse, regional and buffered results

| protocol | name | AirHitam | Palong | Serting | composite | delta_incumbent | delta_coords |
| --- | --- | --- | --- | --- | --- | --- | --- |
| block160 | coords | 0.006423 | 0.017507 | -0.009299 | 0.004877 | -0.209331 | 0.000000 |
| block160 | incumbent | 0.032889 | 0.366260 | 0.243474 | 0.214208 | 0.000000 | 0.209331 |
| block160 | oof_skill | 0.057961 | 0.391197 | 0.293726 | 0.247628 | 0.033420 | 0.242751 |
| buffer160 | coords | -0.007369 | 0.013343 | -0.015463 | -0.003163 | -0.060932 | 0.000000 |
| buffer160 | incumbent | 0.029301 | 0.051345 | 0.092663 | 0.057769 | 0.000000 | 0.060932 |
| buffer160 | oof_skill | 0.025334 | 0.057933 | 0.109448 | 0.064238 | 0.006469 | 0.067402 |
| buffer80 | coords | -0.005402 | 0.056494 | 0.015922 | 0.022338 | -0.106969 | 0.000000 |
| buffer80 | incumbent | 0.019805 | 0.251141 | 0.116975 | 0.129307 | 0.000000 | 0.106969 |
| buffer80 | oof_skill | 0.028893 | 0.313927 | 0.169484 | 0.170768 | 0.041461 | 0.148430 |
| quad | coords | 0.008651 | 0.046167 | 0.012224 | 0.022347 | -0.179801 | 0.000000 |
| quad | incumbent | 0.078258 | 0.397938 | 0.130249 | 0.202148 | 0.000000 | 0.179801 |
| quad | oof_skill | 0.090496 | 0.429165 | 0.200264 | 0.239975 | 0.037827 | 0.217628 |

## Repeated whole-block sensitivity

| estate | count | mean | std | min | max | wins |
| --- | --- | --- | --- | --- | --- | --- |
| AirHitam | 10 | 0.024509 | 0.009392 | 0.015247 | 0.044462 | 10 |
| Palong | 10 | 0.029802 | 0.014272 | 0.010532 | 0.053851 | 10 |
| Serting | 10 | 0.049027 | 0.011826 | 0.024130 | 0.065145 | 10 |
| composite | 10 | 0.034446 | 0.007254 | 0.026639 | 0.047549 | 10 |

Seeds401–410 where complete. These reuse outcomes and are sensitivity checks, not independent replication.

## Inspection overhead

| name | estate | budget | recall | enrichment | inspections | found | false_inspections | false_per_found |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| incumbent | AirHitam | 0.250000 | 0.453125 | 1.812500 | 294.250000 | 29.000000 | 265.250000 | 9.146552 |
| incumbent | Palong | 0.250000 | 0.841270 | 3.365079 | 199.000000 | 53.000000 | 146.000000 | 2.754717 |
| incumbent | Serting | 0.250000 | 0.685185 | 2.740741 | 148.000000 | 37.000000 | 111.000000 | 3.000000 |
| oof_skill | AirHitam | 0.250000 | 0.500000 | 2.000000 | 294.250000 | 32.000000 | 262.250000 | 8.195312 |
| oof_skill | Palong | 0.250000 | 0.825397 | 3.301587 | 199.000000 | 52.000000 | 147.000000 | 2.826923 |
| oof_skill | Serting | 0.250000 | 0.685185 | 2.740741 | 148.000000 | 37.000000 | 111.000000 | 3.000000 |

AirHitam50% at25% inspection is half, not a strict majority. Palong recall falls one positive versus incumbent despite a small AP increase. These binary budgets omit Middle trees; actual inspection budgets including unknown Middle status differ. V triage diagnostics were unavailable.

## Feature signs and regime evidence

| feature | AirHitam | Palong | Serting |
| --- | --- | --- | --- |
| NDRE1_contrast35 | -0.566518 | -0.583065 | -0.420006 |
| NDVI_contrast35 | -0.237650 | -0.587976 | -0.720171 |
| log_green_red | 0.912930 | 1.324290 | 0.984535 |
| ndre_contrast | -0.324642 | -0.973266 | -1.024788 |
| qNDRE | -0.141656 | -0.264557 | -0.348065 |
| qNDVI | 0.050219 | -0.381125 | -0.452572 |
| raw_NDVI | -0.356979 | -0.978579 | -1.130362 |

Conditional qNDVI is positive in AirHitam despite a negative marginal Cohen d, a collinearity example. NDVI/NDRE local contrasts and rawNDVI have negative conditional weights across all estates. Cross-estate marginal signs do not justify forcing every conditional coefficient. Compact sign-constrained offsets did not add balanced skill.

| estate | binary_rows | positives | L_blocks | U_blocks | median_historical_height | q25_historical_height | q75_historical_height | L_ndvi_sd | U_ndvi_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AirHitam | 1177 | 64 | 33 | 37 | 8.975308 | 6.012346 | 11.259259 | 0.015506 | 0.026156 |
| Palong | 796 | 63 | 19 | 28 | 8.358025 | 3.663580 | 11.163580 | 0.034354 | 0.030638 |
| Serting | 592 | 54 | 9 | 20 | 0.703704 | 0.222222 | 1.345679 | 0.025164 | 0.027122 |

## Runtime and final artifacts

Final submission is exact V2 source. Fresh1/4CPU output agreement is exact; target permutation discrepancies<4e−16. Slowest observed1/4CPU call~9.4s, max observed childRSS~.318GiB, within300s/4GiB caps. Reports fresh_runtime_contract.json,import_audit.json,dataset_audit.json,final_selfcheck.txt,final_cv.txt and source hashes are authoritative. Requirements lightgbm==4.7.0 and threadpoolctl==3.8.0; GPU/image libraries are preparation-only. All9derived tables7220exact keys/noNaNs/no forbidden names/no symlinks,43.80MiB. Four tables are needed for inference:triage_v12,dino_sar,gee_quality,temporal_optical. Final4344aligned U scores are final_unlabelled_ranking.parquet.

Full-L AirHitam correction weights are nearly identical forV1/V2 (1 vs.9995), yet reported noisy V AirHitam differs~.0072. This illustrates cached source-hash noise and prevents attributing that estate difference to the method. V2 vs previous-session final .194809 is only+.004843 and uses different cached noise; superiority over that prior model is not established. No claim of statistical promotion or Palong noninferiority. Twelve V queries intentionally remain unused after repeated mechanisms show diminishing returns.


## Final interpretation

The main useful result is a shared, block-honest confidence rule. It reallocates trust in the inherited ridge anchor by measured OOF ranking skill, rather than its optimistic fitted enrichment. The selected candidate has balanced noisy V point gains and a positive fixed-OOF composite interval versus the incumbent. It does not conclusively improve the previous session: the L composite difference is near zero, the previous model is stronger on Palong L, and the V difference is comparable to noise.

Follow-up research has diminishing returns. A regime-dependent radius recovers a little Serting performance, but changes only one estate relative to the checkpoint and does not qualify under the balanced-improvement discipline. Looser global curvature improves some region holdouts but weakens AirHitam far from labels. More repeated confidence estimates are less assignment-sensitive in principle but add little empirical benefit; SE corrections deliberately relax protection where skill is uncertain, and do not prove better transfer.

New independent features did not provide a strong common disease signal. Satlas increases AirHitam L but decreases Serting relative to its parent, with weak wide-buffer performance. The raw-patch comparison helps distinguish learned representations from plain support/context effects. Terrain and Dynamic World mostly reflect geography and management; they harm AirHitam. Observation-quality weighting also lowers all-estate composite. Compact source-consistent directions fail to add independently useful ranking. These are negative results for these implementations and data, not evidence that the physical mechanisms are irrelevant.

Operationally, AirHitam remains limiting. Half of its positives appear within the top quarter under L CV, requiring about 8.2 false inspections per positive found. Palong captures about 82.5% with about 2.8 false inspections per positive; Serting captures 68.5% with about 3.0. These estimates exclude Middle rows and do not predict unlabelled outcomes. Prospective whole-block inspection and stand-management history remain the highest-value next evidence.
