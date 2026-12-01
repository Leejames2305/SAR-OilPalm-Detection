# Oil-palm disease triage — Epoch 2, session 261201-s001-open

The current experimental nominee is `regime_selector`, a single shared ridge-logistic pipeline with transparent observed-regime profiles. Official80m composite lift is **.252423**, versus incumbent **.241445**, delta **+.010978**. Noisy Epoch2 V lift is **.192902**, delta incumbent **+.014549**, delta coordinates **+.151601**. AirHitam and Serting improve in point estimates; Palong predictions remain identical to incumbent. **The required statistical consistency criterion is not established:** the paired original-block bootstrap interval crosses zero. This is a checkpointed research nominee, not a proven disease detector or a claim that all promotion criteria are satisfied.

## Data, equal trust and Epoch 2 baseline

L contains2876 trees; binary denominators1177/796/592 and positives64/63/54 for AirHitam/Palong/Serting. Palong184 and Serting127 Middle rows remain available for fold assignment and every output ranking, but are excluded from binary fitting/scoring. U contains4344 trees,1334/1684/1326 by estate. All three estates' labels are verified equally. Outdated contrary statements in older reports are rejected. No sealed labels/split assignments or forbidden repository were accessed. No Epoch1 V number is compared to an Epoch2 result.

Official baseline lift A/P/S .099725/.385871/.238740, composite .241445. NDVI baseline CLI composite .0301. Standardized-coordinate distance15-NN lift .014552/.052799/-.012599, composite .018251. The supplied Epoch2 incumbent V anchor is .178353 (.072071/.305425/.157564). Only new Epoch2 verifier comparisons are used.

## Stand-regime diagnostics and profile grounding

10-NN positive/negative neighbor-positive ratios are **1.435/4.677/4.364**. Positive neighbor prevalence .0781/.2603/.2944 versus healthy-tree neighbor prevalence .0544/.0557/.0675. These are descriptive training-label clustering diagnostics, not leakage-prone same-block predictive features.

Historical height mean8.77/7.62/.75m, CV.418/.516/1.115. The source is historical Meta/WRI canopy imagery; near-zero Serting estimates are an **uncertain historical-support regime**, not measured current height or exact palm age. Labelled NDVI SD.0155/.0344/.0252 versus U SD.0262/.0306/.0271. AirHitam L has28 trees below-2.5SD while U has132;98 U below-3SD. Regime evidence supports different regularization of context and feature interactions, without attributing differences to label reliability.

Marginal Cohen d flips across estates for height_mean6 (+.158/-.274/-.363), height_contrast6 (+.148/-.358/-.430), log_green_red (+.400/-.175/-.121) and deblur_GRVI (+.440/-.210/-.142). NDRE/local contrast signs agree. Some Epoch1 manual observations do not persist: ndvi_sd20 and ndvi_edge have negative marginal shifts in all three on Epoch2. Conditional coefficients differ further under collinearity; see marginal_signs.csv, baseline_coefficients.csv and regime_selector_coefficients.csv. We do not infer disease specificity from a positive/negative regression coefficient.

The selector is training-observable and deliberately simple:

| observed regime | rule | model controls |
| --- | --- | --- |
| historical-low-canopy support | union-covariate median height<2m | clip standardized features±3; context_weight=.5 |
| narrow optical support and sparse positive clustering | training binary NDVI SD<.022 and10-NN clustering ratio<2.5 | clip±3; linear NDVI/coordinate basis |
| remaining context-rich regime | otherwise | incumbent topology and weights |

On these data the rules map to Serting/AirHitam/Palong respectively. All use C=.15, the same feature blocks, balanced logistic objective, equal-source optical prior and capped tail floor. The rule is refit from training labels/covariates in each outer fold; thresholds were chosen exploratorily from L diagnostics, not prespecified biological age boundaries. Source pooling remains enabled because off/physical-only/sign-agreement restrictions lose performance locally. Future measured age/management metadata should replace these proxies. `profiles_v1` is the explicit estate-table control; `regime_selector` matches its conservative profile table exactly on all completed primary/secondary folds.

## Unified model and execution recipe

Training binary rows supply all fitted scalers and model-internal PCAs. The design combines provided NDVI plus local-metre coordinates; optional degree2 interactions weighted.3;12 quality optical/context contrasts weighted.5;8 AlphaEarth2025 local-contrast PCs weighted.5; historical height summaries weighted.35 with3/1/1m uncertainty floors;9 deblurred spectral indices weighted.3;8 October103m DINO SAR PCs weighted.3. The context_weight multiplies the last four contextual blocks. The intercept feature is10. Balanced logistic loss and ridge C=.15 are optimized with L-BFGS-B. Other estates' equally weighted optical coefficients provide the source-prior centre; other-source contextual/spatial coefficients never transfer directly.

A protected quality-NDVI/spatial core uses .5 provided NDVI+.5 qNDVI_p75. Its score is quantile-matched to the joint fit. For standardized provided NDVI below-2.5, with smooth half-width.35, an upward-only floor is capped around the training75th score percentile plus a.1-SD weak core slope. This inherited guard preserves ranking safety; it is not evidence that every low-vigor tree is diseased. No Middle label is converted to a positive.

Runtime is CPU-only, offline, no inference-time extraction or writes, exact-key joins through ctx datasets_dir. Scores are aligned finite float64 priorities for every U row. Required runtime datasets: triage_v12,dino_sar,gee_quality. Carried raw-to-feature provenance has known gaps from earlier sessions: exact historical compact/highres/crown source reconstruction is not fully established even though packaged tables/model refits reproduce. The new terrain extraction is independently reproducible from its script/manifest.

## Experiments and paired comparisons

All values are pooled OOF step-function AP minus binary prevalence; composite is an unweighted mean. Shared official folds include Middle before exclusion. Full100+ recipe matrix and secondary diagnostics are in experiments.csv/experiments_paired.csv; frozen configs in configs.json and decisive code snapshots under candidates/.

| model | AirHitam | Palong | Serting | composite | delta_incumbent | delta_coords |
| --- | --- | --- | --- | --- | --- | --- |
| incumbent | +0.09973 | +0.38587 | +0.23874 | +0.24145 | +0.00000 | +0.22319 |
| coords | +0.01455 | +0.05280 | -0.01260 | +0.01825 | -0.22319 | +0.00000 |
| protected | +0.04255 | +0.28124 | +0.15634 | +0.16004 | -0.08140 | +0.14179 |
| poly_none | +0.10805 | +0.33334 | +0.22959 | +0.22366 | -0.01778 | +0.20541 |
| clip3 | +0.10698 | +0.40676 | +0.22514 | +0.24629 | +0.00485 | +0.22804 |
| shrink_context | +0.08858 | +0.39757 | +0.26343 | +0.24986 | +0.00842 | +0.23161 |
| sign_core | +0.09499 | +0.40546 | +0.22423 | +0.24156 | +0.00012 | +0.22331 |
| profiles_v1 | +0.10797 | +0.40546 | +0.26343 | +0.25895 | +0.01751 | +0.24070 |
| profiles_monotone | +0.10951 | +0.40525 | +0.26278 | +0.25918 | +0.01774 | +0.24093 |
| regime_selector | +0.10797 | +0.38587 | +0.26343 | +0.25242 | +0.01098 | +0.23417 |
| quality_regime | +0.11792 | +0.38461 | +0.26958 | +0.25737 | +0.01593 | +0.23912 |
| regime_compactAE | +0.13160 | +0.38587 | +0.29138 | +0.26962 | +0.02817 | +0.25137 |
| spatial80 | +0.09903 | +0.38692 | +0.23769 | +0.24121 | -0.00023 | +0.22296 |
| spatial_profile | +0.10792 | +0.40675 | +0.26295 | +0.25921 | +0.01776 | +0.24096 |
| bag80 | +0.07351 | +0.38248 | +0.22222 | +0.22607 | -0.01538 | +0.20782 |
| bag_profiles | +0.10210 | +0.39982 | +0.25397 | +0.25197 | +0.01052 | +0.23371 |
| regime_covshift | +0.10335 | +0.38247 | +0.25022 | +0.24535 | +0.00390 | +0.22710 |
| regime_signagree | +0.10651 | +0.38307 | +0.24460 | +0.24473 | +0.00328 | +0.22648 |
| terrain_weak | +0.10964 | +0.38533 | +0.26685 | +0.25394 | +0.01250 | +0.23569 |
| terrain_full | +0.09173 | +0.37491 | +0.27343 | +0.24669 | +0.00524 | +0.22844 |
| radiometry_weak | +0.10892 | +0.38527 | +0.26286 | +0.25235 | +0.01091 | +0.23410 |
| sensor_context_only | +0.10643 | +0.33748 | +0.26059 | +0.23484 | -0.00661 | +0.21658 |
| coordinates_quadratic | +0.00182 | +0.10672 | -0.02561 | +0.02764 | -0.21380 | +0.00939 |
| optical_rgb60 | +0.09666 | +0.38059 | +0.27896 | +0.25207 | +0.01062 | +0.23382 |
| optical_nrg60 | +0.08129 | +0.37431 | +0.25466 | +0.23675 | -0.00469 | +0.21850 |
| optical_rgb100 | +0.08657 | +0.36624 | +0.22187 | +0.22490 | -0.01655 | +0.20664 |
| optical_nrg100 | +0.08283 | +0.37690 | +0.22635 | +0.22870 | -0.01275 | +0.21044 |
| optical_rgb60weak | +0.10804 | +0.38854 | +0.26460 | +0.25373 | +0.01228 | +0.23548 |
| optical_nrg60weak | +0.10368 | +0.38697 | +0.26269 | +0.25111 | +0.00967 | +0.23286 |
| optical_rgb_residual | +0.10858 | +0.38780 | +0.26476 | +0.25371 | +0.01227 | +0.23546 |
| optical_nrg_residual | +0.10504 | +0.38692 | +0.26483 | +0.25226 | +0.01082 | +0.23401 |
| optical_dual_residual | +0.10716 | +0.38916 | +0.26570 | +0.25401 | +0.01256 | +0.23576 |

Mechanisms tested: profile regularization/shape, optical/context block shrinkage, explicit partial-derivative monotonicity, protected-core blending and a corrected legacy s009 reproduction, source-sign restrictions, complete-block subagging, block-crossfitted spatial-evidence residuals, cloud-quality quantile integration/radiometry, target-support covariate weighting, context PCA rank/spectral shrinkage, coordinate ablations, and independently extracted terrain.

Strong global shrinkage and the reconstructed s009 protected offset lose skill. New s009_union uses original union block anchoring, and at most5 inner folds where feasible; it is explicitly a corrected reconstruction, not byte-identical s009. A hard fivefold nested failure on four remaining blocks was fixed for stress testing; partial failed runs are not treated as complete evidence. Block averaging12 subsets at80% blocks reduces effective label support and loses AirHitam performance. Spatial residuals use original-block-crossfitted offsets/evidence and constrained nonnegative slope, but add almost no gain. Target-support density-ratio weighting is label-free on target covariates but does not consistently help. Sign-agreement filtering of source marginal shifts also does not establish improvement. Terrain changes are negligible or adverse.

## Epoch 2 noisy V milestones

| query | architectural milestone | AirHitam lift | Palong lift | Serting lift | composite | delta incumbent | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
|1|explicit profiles with spatial-only rich-estate geometry|.075193|.276585|.198265|.183348|+.004994|reject Palong loss-.028840|
|2|observable regime selector retaining rich-regime incumbent|.076838|.310407|.191463|.192902|+.014549|checkpoint; A gain noise-scale; P unchanged|
|3|explicit nonpositive NDVI derivatives|.066666|.302641|.190977|.186762|+.008408|no two-estate gain|
|4|cloud-quality median/p75 integration|.070790|.304725|.200125|.191880|+.013527|no established gain over simpler selector|
|5|four AlphaEarth PCs in weak-support regimes|.061458|.307279|0.191118|.186619|+.008265|reject AirHitam loss despite large L gain|

Noise sigma.005 is cached per content hash. Palong's query2 delta+.004982 is **pure scorer noise** because its scores are unchanged. Other noise-scale differences must not be called proven improvements. No cosmetic rehashes or estate-wise V grids were used. Query5 is a genuine lower-rank architecture selected on L; its rejection illustrates CV-selection uncertainty. The later GPU embedding trials failed L-only balanced/repeated criteria and were not sent to V. Five of15 V queries were used;10 remain. Query3 per-estate evidence was transcribed from the actual tool response and is labelled as such, while the budget history independently confirms the composite/hash.

## Spatial generalization and uncertainty

Original80m groups anchor local origin/minimum/mean latitude on all L+U covariates. Repeated plans reassign complete original blocks only.160m blocks aggregate those original units. Whole-block quadrants assign each original80m block by its grid centre. An initial coordinate-point quadrant implementation could split original blocks; its scores are archived as quadpoint and excluded from final scientific tables. Official80m CV and repeat/bootstrap evidence were never affected. fold_audit.csv verifies zero shared original blocks in all final protocols.

| protocol | estate | lift | delta_incumbent | delta_coords |
| --- | --- | --- | --- | --- |
| block160 | AirHitam | +0.06014 | +0.02725 | +0.05372 |
| block160 | Palong | +0.36626 | +0.00000 | +0.34875 |
| block160 | Serting | +0.27865 | +0.03518 | +0.28795 |
| buffer160 | AirHitam | +0.03632 | +0.00699 | +0.04368 |
| buffer160 | Palong | +0.05134 | +0.00000 | +0.03800 |
| buffer160 | Serting | +0.12899 | +0.03633 | +0.14445 |
| buffer80 | AirHitam | +0.02088 | +0.00108 | +0.02628 |
| buffer80 | Palong | +0.25114 | +0.00000 | +0.19465 |
| buffer80 | Serting | +0.16764 | +0.05066 | +0.15172 |
| official | AirHitam | +0.10797 | +0.00824 | +0.09341 |
| official | Palong | +0.38587 | +0.00000 | +0.33307 |
| official | Serting | +0.26343 | +0.02469 | +0.27603 |
| quad | AirHitam | +0.08138 | +0.00937 | +0.08780 |
| quad | Palong | +0.34283 | +0.00000 | +0.25733 |
| quad | Serting | +0.21568 | +0.06907 | +0.20146 |

The160m exclusion stress test can retain only46/16/78 training trees (minimum by estate),1/2/7 positives. Its poor absolute performance is a support limitation, not an expected deployment score. Image patches103m across can overlap under unbuffered80m CV;160m nearest-test exclusion challenges this overlap. AlphaEarth and historical landscape features also carry broad spatial context, so neither CV nor buffering demonstrates a pathogen-specific signature.

Ten frozen whole-block assignments101–110 improve composite10/10. Mean delta incumbent **+.017646**; AirHitam+.012909 (9/10 wins), Palong exact0, Serting+.040030 (10/10). There are only33/19/9 labelled original blocks and23/12/8 blocks containing positives. Repeats reuse labels and are dependent. A4000 paired bootstrap resamples original80m blocks independently per estate, sharing multiplicities across models/repeats. Composite frozen10 delta95% **[-.009757,+.029974]**, official deltaCI **[-.013483,+.022397]**. Both cross zero. Frozen10 composite delta coordinatesCI[+.148652,+.287170]. The bootstrap is conditional on this adaptive campaign, does not refit models or correct recipe/threshold selection, and may understate uncertainty from correlated blocks. **Criterion1 remains unresolved; this session has not established a statistically qualified promotion.**

## Inspection yield, tails and limitations

At binary top25% OOF recall, incumbent→selector is AirHitam45.31%→40.63%, Palong84.13%→84.13%, Serting68.52%→70.37%. AirHitam therefore remains below majority capture and loses recall at this budget despite its AP improvement. Top10% enrichment A/P/S is2.656/6.603/4.111 for the selector. Middle-inclusive rankings consume additional inspection slots; inspection_budgets.csv reports both conventions. Scores are not probabilities, and false-positive workload must be assessed at the actual inspection budget.

U tail Spearman(score,-NDVI) .2683/.2492/.5735. AirHitam z<-2.5 mean percentile85.04,91.67% topquarter;z<-3 mean86.98,100% topquarter, versus incumbent84.51/86.46 and91.67%/100%. The guard already protected the Epoch2 incumbent; this campaign did not repair an observed unprotected tail failure. There are no U outcomes here to establish disease specificity of these priorities. Across official AirHitam OOF low-NDVI tail34 trees, only1 positive, with27 tail false positives in the global topquarter. Physiological stress, young/empty crowns, soil mixture and registration remain confounded.

Remote-sensing disease screening is followed by the out-of-scope on-site polarized-imagery inspection. No claim of causal pathogen identification, new-estate transfer, calibrated prevalence, exact stand age, or prospective field benefit is warranted. Broader regions, independent estate/year data and actual age metadata remain necessary.

## Literature and evidence provenance

Public search tool returned an HTTP500 server error. Primary pages were fetched directly using requests; HTML/text and fetch_log.json are under literature/.

- [Roberts et al., spatially structured cross-validation](https://doi.org/10.1111/ecog.02881): crossref metadata verified; publisher body403. Supports the rationale for separation, not any numeric result here.
- [Saito and Rehmsmeier, precision-recall for imbalance](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432): motivates PR diagnostics rather than accuracy. We use the task's exact AP definition from [sklearn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- [Oquab et al., DINOv2](https://arxiv.org/abs/2304.07193): frozen generic image representation; its application to SAR/S2 display channels is an experimental domain transfer.
- [Brown et al., AlphaEarth Foundations](https://arxiv.org/abs/2507.22291): multi-source geospatial embeddings. This paper does not establish palm pathogen specificity or verify carried2025 data availability; carried table provenance is reported separately.
- [NASA NASADEM catalog](https://developers.google.com/earth-engine/datasets/catalog/NASA_NASADEM_HGT_001): historical30m elevation source for terrain experiment. TPI/roughness are terrain proxies, not measured waterlogging.
- [Journal of Oil Palm Research, drone hyperspectral OBIA](https://doi.org/10.21894/jopr.2024.0025): supports investigating crown-scale spectra. Its accuracy result and sensor/validation setup are not comparable to this80m-block severe-imbalance triage task.

## Reproduction and artifacts

Run research/diagnostics.py, campaign.py with configs.json model names, extensions.py for spatial/ensemble trials, reference_comparison.py for corrected s009, summarize.py for authoritative cached metric reconstruction, uncertainty.py for paired block bootstrap, final_diagnostics.py and plots.py. Final offline validation uses agentrsi selfcheck and agentrsi cv. research/contract.py tests fresh subprocesses with4CPUs, socket calls blocked and scratch cwd. Frozen candidate source is authoritative; the evolving research engine contains unselected experiments. Final selfcheck/CV, hashes, pin and dataset audits will be refreshed at exit. No model extraction credentials are embedded in submission or datasets.


## Uniform versus regime controls on frozen assignments

| model | AirHitam | Palong | Serting | composite |
| --- | --- | --- | --- | --- |
| clip3 | +0.05860 | +0.41272 | +0.23821 | +0.23651 |
| coords | +0.01629 | +0.05786 | -0.00891 | +0.02175 |
| incumbent | +0.05487 | +0.38939 | +0.23400 | +0.22609 |
| none_clip | +0.06778 | +0.39520 | +0.23287 | +0.23195 |
| regime_selector | +0.06778 | +0.38939 | +0.27403 | +0.24373 |
| shrink_context | +0.04672 | +0.40778 | +0.27403 | +0.24285 |
| sign_core | +0.04713 | +0.41200 | +0.24470 | +0.23461 |

The selector's frozen10 composite.243734 exceeds the best uniform contextual shrinkage.242846 by only.000888. Its advantage over the supplied incumbent is.017646. We do not claim that the regime thresholds universally beat uniform regularization. Thresholds and initial recipes were explored on these same L labels; frozen assignments reduce a particular fold-selection effect without creating an independent dataset. The profile table is useful for review and later age metadata, but its scientific benefit remains modest and uncertain.

Conditional log_green_red coefficients are positive in all estates (.914/1.324/.996) despite negative marginal shifts in Palong/Serting. The source-prior and collinear optical predictors create suppressor effects. Removing pooling, restricting to marginal sign agreement or imposing a marginal-sign interpretation on conditional coefficients did not improve the balanced results. Historical height_mean6 conditional signs remain+.430/-.284/-.115. The final joint fit is not globally monotonic in a latent vigor variable; the explicit tail floor remains necessary. With guard disabled, AirHitam U extreme tail z<-3 averages48.75th percentile,20.4% topquarter; the guarded nominee achieves86.98th/100%. This is a safety correction, not proof that all severe low-vigor crowns are diseased.

## New independent covariates and GPU experiments

NASADEM elevation/slope/aspect and TPI/roughness30/90/180m plus grid Laplacian were extracted from the [primary NASADEM GEE collection](https://developers.google.com/earth-engine/datasets/catalog/NASA_NASADEM_HGT_001). The source is historical SRTM terrain, not a measured hydrological wetness index. All7220 exact keys,14columns,zeroNaNs. Compact/weak/full terrain additions fail to establish repeatable gain over the selector; no V spent. Terrain neighborhood support and sensor artifacts require spatial caution.

A first L4 VM startup failed after180s. A T4 retry successfully ran a frozen DINOv2 ViT-S/14 encoder on label-free cloud-controlled Sentinel-2 chips. No labels were uploaded. Four views combine RGB or NIR/red/green with6px(~60m) or10px(~100m) context; fixed reflectance display scales,224px bilinear upsample and ImageNet normalization precede CLS384 extraction. Each view is compressed covariate-only to32 PCs on all7220 trees (82.0–88.2% variance retained). Downstream8-PC fitting uses training rows only. All source patches have100% finite positive support, so no local filling affected the representations. Encoder commit and weight SHA256 are frozen; raw output SHA256 and PCA transforms are archived in provenance/dino_optical. The GPU runtime was explicitly stopped; broker reports298.292GPU seconds used (~4.97min), no active VM.

The resulting dino_optical table7220×131 is4.15MiB and is retained as a reusable label-free asset. RGB60 at weight.3 scores official.096659/.380588/.278961: a single-estate gain with AirHitam/Palong losses. NRG and wider patches fail balanced validation. At weight.15, RGB60 is nearly neutral on official CV (.253728 composite), but its3-repeat mean is lower than the selector. We also fit block-crossfitted ridge-logistic residuals, bounded to±.3 scores, to compare compact offsets with joint collinear fitting; they do not show a repeated balanced gain. No optical embedding variant replaces the nominee or consumes a V query. Retaining negative-result features does not imply disease-specific validity.

The primary [oil-palm hyperspectral OBIA study](https://doi.org/10.21894/jopr.2024.0025) motivates evaluating canopy-scale optical observations; its drone sensor, targets and validation differ from this task, so its classification accuracy is not used as an attainable benchmark here.

## Reproducibility, packaging and remaining limits

Final selfcheck passes and official CLI CV returns composite.2524, A/P/S lifts.1080/.3859/.2634. Packaged source exposes six-control REGIME_PROFILES and uses the same model family in every estate. It is semantically identical to V query2: all18 U/fold comparisons give maximum difference0 at one CPU (packaging_equivalence.json). Palong is also exactly identical to incumbent on U and every official fold (palong_incumbent_equivalence.json). No cosmetic V rescore was requested after formatting/profile-table cleanup.

Fresh four-CPU subprocesses return finite aligned float64 vectors, ~.18–.22s/estate, peak~286MiB. Across CPU counts numerical solver differences are about6e-5 or less, not byte-identical scores. The official checks run the selected code; research contract additionally disables socket creation and changes cwd to scratch. The runtime reads only submission helpers and datasets, writes no persistent files and imports only the six base libraries plus explicitly pinned threadpoolctl==3.8.0. No GPU, GEE, rasterio, requests, plotting or network dependency is imported at inference. Final import_audit.json/contract evidence and dataset audit record hashes, keys and hygiene.

The original carried library remains self-contained for offline model refits. Its historical consolidated-source raw extraction provenance is incomplete: some scripts refer to earlier compact/canopy/crown inputs not staged here. We preserve/checksum the trusted carried tables and do not claim a complete raw-imagery rebuild of those historical sources. New terrain and optical feature generation is supplied with reproducible extraction/compression scripts; GEE access is required only for preparation. Offline inference does not require credentials or any preparation service.

Artifacts: submission/pipeline.py,model_engine.py,requirements.txt,config.json; report/selection.json,REPORT.md,HANDOFF.md; experiments and paired/official/farfield/frozen summary CSVs; report/results OOF NPZ; verifier query records/history; regimes/signs/coefficients/tails/inspection budgets/error subsets; bootstrap_method.json and regime_selector_bootstrap.csv; dataset/import/fold/subprocess/packaging audits; figures/inspection_curves and unlabelled_tail_safety PNG/PDF; literature primary-page archive; research scripts and frozen candidate sources. Data tables remain only under datasets, with manifests and extraction scripts. No summaries or fitted risks are stored inside datasets.

Final execution evidence: `bash /app/research/reproduce.sh` refits the frozen nominee/comparators and regenerates diagnostics. Optional preparation/reporting pins are in research/preparation_requirements.txt; GPU preparation pins are preserved in the launch record. Eight derived tables total 36.505 MiB. The unused optical table file is4.147MiB (its in-memory footprint is3.739MiB). Full campaign now contains 108 model recipes and 1920 estate/protocol results, including explicit comparators; adaptive multiplicity is a limitation.
