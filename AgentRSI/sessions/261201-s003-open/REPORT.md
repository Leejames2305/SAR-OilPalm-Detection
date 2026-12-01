# Oil-palm triage: bounded nonlinear refinements and transfer stability

Session 261201-s003-open, Epoch 2. The experimental nominee in `/app/submission` is **protected_adaptive_previous**. The supplied incumbent is unchanged. All three estates' ground truth is equally trusted.

## Decision and scientific status

The protected adaptive hybrid trades some headline gain for a tighter L uncertainty interval and a smaller observed Palong V loss. Official 80 m lift is **.129066/.395063/.279837**, composite **.267988**, versus incumbent **.099725/.385871/.238740**, composite **.241445**. Fixed-OOF paired whole-block composite delta 95% is **[+.006839,+.048552]**. Repeated original-block results are listed below, with 5 completed assignments and mean composite delta +0.026685. Its simpler confidence-scaled parent improves every estate over ten assignments, with mean composite delta +.020222.

Noisy V9 lift is **.097898/.304123/.173314**, composite **.191778**, delta **+.013425** vs incumbent and **+.150476** vs coordinate-only. V deltas are A **+.025827**, P **−.001302**, S **+.015750**. Palong's point loss is smaller than the stated noise SD .005, but this does not establish noninferiority. **A statistically qualified promotion is not established.** V is one adaptively consulted validation split, no V labels or split assignments were accessed, and no V block-bootstrap or V operational diagnostics are available from this scorer. L intervals exclude refitting and model-selection uncertainty. The final candidate replaced V6 under the rule frozen in pre_final_comparison.json: V composite at least .003 higher, Palong delta at least −.005, two estate deltas at least +.01, and L bootstrap lower bound at least +.005. All conditions were met; this is a selection safeguard, not a significance test.

The previous session's higher V composite (~.1991 in its final evaluator; its in-run V7 ~.2010) had wider L paired-block uncertainty and a Palong regression. Current V9 is a more conservative experimental nominee; it does not dominate the previous nominee on every metric. Avoid describing it as deployable or definitively superior.

At top 25% of scored binary trees, nominee recall is **50.000%/85.714%/68.519%**. AirHitam reaches half, but still fails strict majority capture. Versus incumbent, it captures three additional AirHitam positives, one additional Palong positive, and the same number in Serting. AP gain is not an operational win at every budget. The downstream polarized on-site system remains out of scope.

## Unified model and confidence rule

All estates share the same ridge-plus-shallow-LightGBM family and feature recipe. The original ridge anchor uses raw NDVI and local coordinates with quadratic interactions, 12 quality/local optical indices, 8 PCA components each from 2025 AlphaEarth local context and October SAR DINO, 3 historical canopy covariates with uncertainty floors, and 9 crown-mixture optical indices. Source-estate conditional optical coefficients define a common shrinkage centre; local labels fit the remaining coefficients. Labels from the other two estates are available through ctx, with equal scientific trust. The richer hybrid selects a compact declarative profile by three-fold original-block CV, penalizing non-reference alternatives by .005 AP. Historical median canopy below 2 m restricts the candidate set to low-canopy profiles. This is a stand proxy, not measured age. Full-L choices are AirHitam source_regularized (C .3, source strength 4, clip 3), Palong capacity (200 trees, lambda 40), and Serting low_context (C .15, context weight .5, clip 3). All outer folds reselect profiles from their training rows. The common confidence bound then protects the original incumbent anchor against the entire selected hybrid's deviation.

The nonlinear branch uses source-normalized static optical/height/deblur covariates and 35 multi-year local-contrast trajectory summaries (seven indices × slope/recent/acceleration/long change/SD). Each estate is standardized using its available training rows. Source-estate classes are balanced and estate sample mass is equalized. LightGBM uses 120 trees (200 in capacity profile), 4 leaves, depth 2, learning rate .035, minimum leaf 70, lambda 20 (40 in capacity profile), L1 .3, colsample .85, fixed seed 561202. No target coordinates enter the nonlinear branch. Its raw scores are scaled to the selected ridge's training mean/SD, then mixed equally with that ridge. Full profile definitions are retained in prior_worker.py.

For original anchor training scores f and training labels y, E is positive enrichment among the highest-scoring floor(.1n) training rows. Set w = 1/max(1,E/3). The selected hybrid's scores t are matched to the original anchor's training mean/SD using predictions on training covariates. Final refinement is s + w*SD(f)*tanh((t−s)/SD(f)). The full-L weights are approximately **.7952/.3828/.5208**, applied to a hybrid already containing a .5 nonlinear mix. The simpler V6 parent used .5/max(1,E/3) directly on the unselected nonlinear branch. E is an in-sample confidence proxy, not an unbiased estimate of generalization. Every outer-fold refit recomputes it using training labels only, so reported OOF performance includes its estimation. The conservative cap can protect a wrongly confident anchor; this limitation motivates prospective validation. It reduces Palong's deviation without an estate-specific V rule.

The inherited budgetfloor guard raises very low NDVI target scores only when the quality-NDVI/spatial core supports them, with the original −2.5 SD onset, .35 transition, .75 risk quantile and .1 tail slope. Thresholds were not swept on V. Predictions are finite aligned ranking scores, not calibrated probabilities. Middle rows are predicted and never discarded from output; binary metric scoring excludes them.

## Validation and uncertainty

Official 5-fold GroupKFold uses exact original 80 m blocks anchored to L∪U coordinate minima and mean latitude. Other-estate labels remain available as authorized. No random tree CV or same-block neighbor stack is used. Repeats 301–310 shuffle whole original blocks into 5 assignments, refitting transforms/models each time. They reuse outcomes and diagnose sensitivity, not independent evidence. Coarse 160 m blocks preserve 80 m blocks. Quadrants assign whole original blocks by their centroids. Buffers 80/160 m remove training trees within that distance of validation trees. Every row receives a prediction; single-class sparse training uses a constant 0 common fallback.

Coordinate-only baseline is distance-weighted 15-NN on training-standardized longitude/latitude. AP is sklearn's tie-aware step-function average_precision_score. Primary lift is AP minus binary prevalence; composite is the unweighted estate mean. Recall uses fractional inclusion within cutoff ties. Fixed-OOF bootstrap draws 4000 whole-block multinomial samples independently within each estate, paired weights shared across models, seed 26120103. It resamples 33/19/9 labelled blocks, not trees. It excludes refits, training-selection variance, V adaptation, future-year and external-estate uncertainty.

| model | reference | estate | point_delta | lo95 | hi95 | fraction_positive | blocks | valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| protected_adaptive_previous | incumbent | AirHitam | 0.029340 | -0.002335 | 0.059059 | 0.964500 | 33 | 4000 |
| protected_adaptive_previous | coords | AirHitam | 0.114513 | -0.003544 | 0.247173 | 0.969250 | 33 | 4000 |
| protected_adaptive_previous | incumbent | Palong | 0.009192 | -0.011031 | 0.038508 | 0.799000 | 19 | 4000 |
| protected_adaptive_previous | coords | Palong | 0.342263 | 0.140482 | 0.453940 | 0.999500 | 19 | 4000 |
| protected_adaptive_previous | incumbent | Serting | 0.041097 | 0.000264 | 0.095537 | 0.977250 | 9 | 4000 |
| protected_adaptive_previous | coords | Serting | 0.292436 | 0.143147 | 0.504304 | 1.000000 | 9 | 4000 |
| protected_adaptive_previous | incumbent | composite | 0.026543 | 0.006839 | 0.048552 | 0.996250 | 61 | 4000 |
| protected_adaptive_previous | coords | composite | 0.249738 | 0.159673 | 0.341748 | 1.000000 | 61 | 4000 |

| model | estate | assignments | mean_delta | sd_delta | min_delta | max_delta | wins | losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| protected_adaptive_previous | AirHitam | 5 | 0.022406 | 0.012720 | 0.010635 | 0.040448 | 5 | 0 |
| protected_adaptive_previous | Palong | 5 | 0.031074 | 0.005723 | 0.025795 | 0.040128 | 5 | 0 |
| protected_adaptive_previous | Serting | 5 | 0.026575 | 0.010293 | 0.015020 | 0.035869 | 5 | 0 |
| protected_adaptive_previous | composite | 5 | 0.026685 | 0.005352 | 0.018760 | 0.032099 | 5 | 0 |

| model | protocol | AirHitam | Palong | Serting | composite | delta_incumbent_composite |
| --- | --- | --- | --- | --- | --- | --- |
| coords | block160 | 0.006423 | 0.017507 | -0.009299 | 0.004877 | -0.209331 |
| coords | buffer160 | -0.007369 | 0.013343 | -0.015463 | -0.003163 | -0.060932 |
| coords | buffer80 | -0.005402 | 0.056494 | 0.015922 | 0.022338 | -0.106969 |
| coords | quad | -0.003097 | 0.053873 | 0.012224 | 0.021000 | -0.170764 |
| incumbent | block160 | 0.032889 | 0.366260 | 0.243474 | 0.214208 | 0.000000 |
| incumbent | buffer160 | 0.029301 | 0.051345 | 0.092663 | 0.057769 | 0.000000 |
| incumbent | buffer80 | 0.019805 | 0.251141 | 0.116975 | 0.129307 | 0.000000 |
| incumbent | quad | 0.046342 | 0.398699 | 0.130249 | 0.191764 | 0.000000 |
| protected_adaptive_previous | block160 | 0.055934 | 0.390657 | 0.279470 | 0.242021 | 0.027813 |
| protected_adaptive_previous | buffer160 | 0.030379 | 0.052516 | 0.101487 | 0.061461 | 0.003692 |
| protected_adaptive_previous | buffer80 | 0.027555 | 0.289968 | 0.146616 | 0.154713 | 0.025406 |
| protected_adaptive_previous | quad | 0.090179 | 0.441103 | 0.181491 | 0.237591 | 0.045827 |

Far-field performance must be read separately from adjacent-block CV. The simpler V6 parent's 160 m buffer composite gain is only +.001288; the final nominee's completed wider-holdout results are recorded in the table above. Neither model should be sold as a robust solution for distant unseen pockets. DINO's ~103 m footprint, optical 40 m background radius, and inherited global crown-mixture inversion can couple nearby blocks. Coarse/buffer tests expose this risk but do not prove complete covariate independence.

## Multi-hypothesis campaign

The campaign covered these mechanisms before settling on confidence-scaled bounded refinement:

- **Residual learning and stability.** Cross-fitted anchor offsets, local/pooled residual logistic trees, train-versus-OOF branch scaling, bounded corrections, block-bootstrap ensembles, source-estate bagging, and stand-conditioned transfer. Residual loss is not better than the strongest hybrid. OOF calibration and ordered CatBoost improve L but regress Palong V. Stable nested profiles choose the same full-L reference as fixed bounded, so no duplicate V query was spent. Risk-controlled stacking based on paired block uncertainty or within-block pairwise loss still chooses nonlinear P and rejects useful-but-small Presto changes; it does not solve L-to-V mismatch.
- **Temporal representation.** Theil–Sen median pairwise slopes, median early/late contrasts, persistent decline indicators, and NDRE residuals after label-free regression on NDVI/NDMI distinguish pigment behavior from vigor/water trajectories. Nested pigment reaches the highest L composite .299448 and improves all 3 repeats, yet V7 loses Palong −.039734. Representation and inner profile adaptation are not externally validated simply because they win repeated L. Protected locked none/pigment ablations retain the confidence rule and show only small differences on L; no per-estate temporal V sweep was performed.
- **Independent frozen encoder.** Extracted 24 monthly S2 windows (October 2024–September 2026), ten SR bands plus NDVI, and froze official Presto weights. Missing modalities are masked; every tree receives the same regional positional token. Pretrained old/recent/full-24/change 128-dimensional codes and identical random-weight controls are retained. Tiny local PCA-ridge additions yield small L gains from full 24-month codes; recent/change and random controls are weak. Raw monthly summaries are weaker. V2 full-24-month ridge is essentially flat overall and dips AirHitam. No PyTorch inference dependency remains.
- **Independent temperature and spectral shape.** Landsat 8/9 annual scene-relative temperature quantiles test a separate stress mechanism, alongside pigment/red-edge shape indices from the new monthly table. Thermal support is entirely absent in Palong (2664 trees), and there is no balanced gain. Strong-temperature interpretation is unsupported. Biochemical proxies, including soil-adjusted/red-edge indices and healthy-conditioned residuals, yield small estate-specific effects; they are not calibrated leaf chemistry.
- **Spatial nuisance control and transport.** Within-block matched case-control rank loss, block-jackknife conditional-coefficient shrinkage, entropy-balanced L/U moment transport, original-block random intercepts and smooth spatial random effects do not beat the balanced checkpoint. Spectral effects remain correlated and some conditional signs differ from marginals. The random-effect centre approximation changes ridge shrinkage and is an exploratory control, not an exact hierarchical posterior.
- **Loss/architecture control.** Shallow symmetric CatBoost ordered boosting with depth 2/3 and a fixed common family improves all 3 L repeats; V5 still loses Palong. A 5-seed bag and no-temporal control were also tested. No generic large-capacity MLP or exhausted SAR window sweep was repeated. Native rasters were not re-extracted because prior two-date/Yamaguchi/window/SAR encoder directions had already failed without a new mechanism.

All completed official 80 m experiments (A/P/S lift; composite; paired deltas) follow. Files under report/invalid_cache_offset are discarded early outputs and are excluded. Summary is reconstructed from valid cached OOF arrays, not append-only logs.

| model | AirHitam | Palong | Serting | composite | delta_incumbent_composite | delta_coords_composite |
| --- | --- | --- | --- | --- | --- | --- |
| selected_pigment | 0.121194 | 0.391316 | 0.385834 | 0.299448 | 0.058002 | 0.281197 |
| previous | 0.122454 | 0.399729 | 0.347794 | 0.289992 | 0.048547 | 0.271741 |
| ordered_bag | 0.109422 | 0.453309 | 0.293032 | 0.285254 | 0.043809 | 0.267004 |
| ordered_depth3 | 0.113205 | 0.447547 | 0.291011 | 0.283921 | 0.042476 | 0.265670 |
| oof_calibrated | 0.119862 | 0.445280 | 0.284117 | 0.283086 | 0.041641 | 0.264836 |
| selected_bounded_stable | 0.126217 | 0.444904 | 0.275219 | 0.282114 | 0.040668 | 0.263863 |
| ordered_depth2 | 0.104570 | 0.444019 | 0.293788 | 0.280792 | 0.039347 | 0.262541 |
| conditioned_bounded | 0.126690 | 0.427790 | 0.279298 | 0.277926 | 0.036480 | 0.259675 |
| bounded_hybrid | 0.124091 | 0.424723 | 0.283134 | 0.277316 | 0.035870 | 0.259065 |
| pigment_temporal | 0.124090 | 0.403547 | 0.299929 | 0.275855 | 0.034410 | 0.257604 |
| selected_bounded | 0.121856 | 0.406536 | 0.296585 | 0.274992 | 0.033547 | 0.256741 |
| blockbag | 0.105649 | 0.425722 | 0.292915 | 0.274762 | 0.033317 | 0.256511 |
| persistent_temporal | 0.107906 | 0.421024 | 0.294261 | 0.274397 | 0.032952 | 0.256146 |
| conditioned | 0.116863 | 0.422472 | 0.281122 | 0.273486 | 0.032040 | 0.255235 |
| blockbag_bounded | 0.116351 | 0.413910 | 0.289564 | 0.273275 | 0.031829 | 0.255024 |
| monthly_tree | 0.118594 | 0.416317 | 0.284233 | 0.273048 | 0.031602 | 0.254797 |
| robust_temporal | 0.116903 | 0.406467 | 0.295376 | 0.272915 | 0.031470 | 0.254664 |
| ordered_static | 0.113527 | 0.402759 | 0.295568 | 0.270618 | 0.029173 | 0.252367 |
| protected_adaptive_pigment | 0.125203 | 0.390032 | 0.294567 | 0.269934 | 0.028489 | 0.251683 |
| transport_hybrid | 0.110187 | 0.418999 | 0.276066 | 0.268417 | 0.026972 | 0.250166 |
| protected_adaptive_previous | 0.129066 | 0.395063 | 0.279837 | 0.267988 | 0.026543 | 0.249738 |
| compact_consensus | 0.112256 | 0.409179 | 0.280415 | 0.267283 | 0.025838 | 0.249032 |
| selected_bounded_oof | 0.119447 | 0.406591 | 0.273481 | 0.266506 | 0.025061 | 0.248256 |
| protected_pigment | 0.125063 | 0.391416 | 0.282151 | 0.266210 | 0.024764 | 0.247959 |
| sourcebag_conditioned | 0.094652 | 0.395170 | 0.303632 | 0.264485 | 0.023039 | 0.246234 |
| protected_agreement | 0.114962 | 0.402909 | 0.275475 | 0.264449 | 0.023003 | 0.246198 |
| compact_ndre | 0.109124 | 0.399875 | 0.283537 | 0.264179 | 0.022733 | 0.245928 |
| anchored_half | 0.118575 | 0.400462 | 0.272939 | 0.263992 | 0.022546 | 0.245741 |
| compact_static | 0.109109 | 0.402482 | 0.277994 | 0.263195 | 0.021750 | 0.244944 |
| rankbag | 0.116683 | 0.393185 | 0.279644 | 0.263171 | 0.021725 | 0.244920 |
| protected_coherence | 0.121391 | 0.396360 | 0.271690 | 0.263147 | 0.021702 | 0.244896 |
| safe_within | 0.117145 | 0.416478 | 0.253329 | 0.262318 | 0.020872 | 0.244067 |
| protected_margin | 0.125084 | 0.382843 | 0.276943 | 0.261623 | 0.020178 | 0.243373 |
| protected_none | 0.120277 | 0.390843 | 0.271296 | 0.260805 | 0.019360 | 0.242554 |
| compact_absolute | 0.104583 | 0.395771 | 0.280081 | 0.260145 | 0.018700 | 0.241894 |
| sourcebag | 0.099951 | 0.381366 | 0.296571 | 0.259296 | 0.017850 | 0.241045 |
| pretrained_all_ridge | 0.128070 | 0.386829 | 0.261498 | 0.258799 | 0.017354 | 0.240548 |
| residual_strong | 0.090007 | 0.415904 | 0.256298 | 0.254070 | 0.012624 | 0.235819 |
| matched_temporal | 0.112708 | 0.391577 | 0.251373 | 0.251886 | 0.010440 | 0.233635 |
| safe_bounded | 0.097065 | 0.401192 | 0.254388 | 0.250882 | 0.009436 | 0.232631 |
| protected_highrank | 0.105558 | 0.393124 | 0.251045 | 0.249909 | 0.008463 | 0.231658 |
| matched_temporal_half | 0.117249 | 0.376008 | 0.256092 | 0.249783 | 0.008338 | 0.231532 |
| bio_all | 0.090973 | 0.395824 | 0.261021 | 0.249273 | 0.007827 | 0.231022 |
| residual_shared | 0.102757 | 0.396175 | 0.248649 | 0.249194 | 0.007748 | 0.230943 |
| bio_decline | 0.092264 | 0.392505 | 0.261161 | 0.248644 | 0.007198 | 0.230393 |
| bio_pigment | 0.096391 | 0.386488 | 0.256922 | 0.246600 | 0.005155 | 0.228350 |
| matched_optical | 0.098483 | 0.378416 | 0.259682 | 0.245527 | 0.004082 | 0.227276 |
| bio_residual | 0.097829 | 0.389725 | 0.248995 | 0.245516 | 0.004071 | 0.227265 |
| pretrained_recent_ridge | 0.104974 | 0.385285 | 0.242896 | 0.244385 | 0.002940 | 0.226134 |
| safe_presto | 0.106562 | 0.385871 | 0.238740 | 0.243724 | 0.002279 | 0.225474 |
| pretrained_change_ridge | 0.092740 | 0.384749 | 0.253157 | 0.243549 | 0.002103 | 0.225298 |
| anchored_rank | 0.101043 | 0.370751 | 0.258079 | 0.243291 | 0.001845 | 0.225040 |
| random_intercept_weak | 0.098695 | 0.390012 | 0.240161 | 0.242956 | 0.001511 | 0.224705 |
| bio_shape | 0.101610 | 0.388109 | 0.238989 | 0.242903 | 0.001457 | 0.224652 |
| random_recent_ridge | 0.099688 | 0.387679 | 0.239285 | 0.242217 | 0.000772 | 0.223967 |
| none_ridge | 0.099725 | 0.385871 | 0.238740 | 0.241445 | 0.000000 | 0.223195 |
| incumbent | 0.099725 | 0.385871 | 0.238740 | 0.241445 | 0.000000 | 0.223195 |
| spatial_effect200 | 0.088329 | 0.395340 | 0.230504 | 0.238058 | -0.003388 | 0.219807 |
| compact_monotone | 0.103781 | 0.353469 | 0.256187 | 0.237812 | -0.003633 | 0.219562 |
| spatial_effect100 | 0.088530 | 0.401780 | 0.218711 | 0.236340 | -0.005105 | 0.218089 |
| monthly_ridge | 0.095056 | 0.376606 | 0.236087 | 0.235916 | -0.005529 | 0.217666 |
| residual_local | 0.076038 | 0.393741 | 0.236660 | 0.235480 | -0.005966 | 0.217229 |
| transport_weak | 0.090541 | 0.383429 | 0.231220 | 0.235064 | -0.006382 | 0.216813 |
| stable_refit | 0.102739 | 0.375578 | 0.226437 | 0.234918 | -0.006528 | 0.216667 |
| stable_shrink | 0.093077 | 0.379612 | 0.223875 | 0.232188 | -0.009257 | 0.213937 |
| thermal_0.15 | 0.099152 | 0.356816 | 0.240536 | 0.232168 | -0.009278 | 0.213917 |
| random_intercept | 0.092578 | 0.366370 | 0.225177 | 0.228042 | -0.013404 | 0.209791 |
| transport_linear | 0.086837 | 0.379521 | 0.216611 | 0.227656 | -0.013789 | 0.209405 |
| matched_physical | 0.089984 | 0.354895 | 0.234297 | 0.226392 | -0.015053 | 0.208141 |
| stable_shrink_full | 0.081932 | 0.374874 | 0.205218 | 0.220675 | -0.020771 | 0.202424 |
| random_intercept_strong | 0.081411 | 0.307695 | 0.215105 | 0.201403 | -0.040042 | 0.183153 |
| thermal_0.35 | 0.066495 | 0.297663 | 0.230625 | 0.198261 | -0.043184 | 0.180010 |
| coords | 0.014552 | 0.052799 | -0.012599 | 0.018251 | -0.223195 | 0.000000 |

## Verifier evidence

NoiseSD.005 is cached per content hash; each model was scored once. Models were selected from L before their milestone query. No per-estate V coordinate ascent, cosmetic rescore, or sealed-outcome access was used. V results guide broad rejection/acceptance and are not fresh independent confirmation. Unused queries are intentionally retained once mechanisms show diminishing returns.

| file | AirHitam | Palong | Serting | composite | delta_incumbent | delta_coords |
| --- | --- | --- | --- | --- | --- | --- |
| v01_bounded.json | 0.094449 | 0.287749 | 0.178867 | 0.187022 | 0.008668 | 0.145720 |
| v02_presto.json | 0.067179 | 0.307211 | 0.167576 | 0.180656 | 0.002302 | 0.139354 |
| v03_conditioned.json | 0.087182 | 0.294167 | 0.173568 | 0.184973 | 0.006619 | 0.143671 |
| v04_blockbag.json | 0.094588 | 0.282583 | 0.176662 | 0.184611 | 0.006258 | 0.143309 |
| v05_ordered.json | 0.093375 | 0.287871 | 0.171510 | 0.184252 | 0.005899 | 0.142950 |
| v06_protected.json | 0.082435 | 0.301977 | 0.178573 | 0.187661 | 0.009308 | 0.146360 |
| v07_pigment.json | 0.100412 | 0.265691 | 0.173086 | 0.179730 | 0.001376 | 0.138428 |
| v08_locked_temporal_ablation.json | 0.086033 | 0.298670 | 0.174142 | 0.186282 | 0.007928 | 0.144980 |
| v09_protected_adaptive.json | 0.097898 | 0.304123 | 0.173314 | 0.191778 | 0.013425 | 0.150476 |

The locked V6−V8 temporal-input contrast is A −.003598, P +.003307, S +.004431, composite +.001380. These differences are small relative to noise and do not establish regime-dependent temporal benefit. V7's pigment representation and inner-profile changes do not isolate temporal representation alone. The final V9 comparison combines already tested profile selection with confidence protection; its outcome was judged under the frozen rule, and no further V queries were made.

## Feature signs, stand regimes and errors

Historical canopy median L height is~8.98 m AirHitam,8.09 m Palong,.69 m Serting. U medians are9.14/7.94/.37 m. These are historical imaging proxies, not measured present palm ages. AirHitam U raw NDVI dispersion grows from.0155L to .0262U; Palong L/U dispersion is.0338/.0306 and Serting.0259/.0271. Label-free stand descriptors do not explain away Palong's validation mismatch. Management history and independent blocks remain necessary.

Marginal qNDVI/qNDRE/qNDMI and local NDRE/NDVI/NDMI contrasts are negative in all 3 estates. Green/red marginald is+.436/−.154/−.103, whereas incumbent-anchor conditional ridge coefficients are+.913/+1.324/+.985. Conditional NDRE contrast coefficients remain−.567/−.583/−.420;NDVI contrast−.238/−.588/−.720. Conditional qNDVI is+.050/−.381/−.453 and conditional NDMI contrast+.480/−.184/+.270. Shared marginal signs do not justify naive joint monotonicity. Full-L associations are descriptive and reuse training outcomes.

`feature_signs.csv`, `cross_estate_signs.csv`, `conditional_weights.csv`, `regimes.csv`, `error_rank_changes.csv`, `labelled_error_map.parquet` and `fold_analysis.csv` hold diagnostics. Score disagreement on U is observable covariate/rank change, not proof that a tree is diseased. No V labels were available to determine the cause of Palong's ranking errors.

## Screening budgets

| model | estate | recall | precision | enrichment | found | false_inspections | false_per_found |
| --- | --- | --- | --- | --- | --- | --- | --- |
| incumbent | AirHitam | 0.453125 | 0.098556 | 1.812500 | 29.000000 | 265.250000 | 9.146552 |
| incumbent | Palong | 0.841270 | 0.266332 | 3.365079 | 53.000000 | 146.000000 | 2.754717 |
| incumbent | Serting | 0.685185 | 0.250000 | 2.740741 | 37.000000 | 111.000000 | 3.000000 |
| protected_adaptive_previous | AirHitam | 0.500000 | 0.108751 | 2.000000 | 32.000000 | 262.250000 | 8.195312 |
| protected_adaptive_previous | Palong | 0.857143 | 0.271357 | 3.428571 | 54.000000 | 145.000000 | 2.685185 |
| protected_adaptive_previous | Serting | 0.685185 | 0.250000 | 2.740741 | 37.000000 | 111.000000 | 3.000000 |

These budgets are conditional on scored Healthy/Unhealthy trees; Middle-inclusive deployment inspections may include additional unknown outcomes. They must not be called false positives without labels. Other10/25/40% budgets are in inspection_budgets.csv. `final_unlabelled_ranking.parquet` preserves all 4344 U rows and exact coordinates. `final_tails.csv` reports low NDVI tail safeguards; unknown U outcomes remain unknown.

## Assets and execution

Ten strict per-tree tables occupy~74.54 MiB, under 128 MiB carryforward threshold. Every table has7220 exact keys, no rounded coordinates/duplicate keys/NaNs/nonfinite/forbidden names/symlinks. New tables: monthly_s2(267 cols),presto(1027 cols),thermal_stress(39 cols). Manifests and extraction scripts accompany each; transient shards, model weights, metadata and logs are under report/provenance. Three Serting January 2025 tree-month spectra missing after the±45-day fallback are interpolated along time. Palong's unavailable thermal variables are constant and supply no temperature information. The pretrained neural model uses no task labels. Random-control embeddings are not a second training objective.

Runtime nominee uses only triage_v12,dino_sar,gee_quality,temporal_optical, loaded through ctx datasets_dir. All writes are scratch-only; no network call is made by fit_predict. Requirements exactly pinlightgbm 4.7.0 and threadpoolctl 3.8.0; other imports are base/stdlib/local. The portable entrypoint copies the base sklearn wheel's bundled libgomp into scratch and launches a fresh CPU worker, avoiding reliance on a system OpenMP installation. No library is downloaded or symlinked. ctx cpus governs worker threads. Final selfcheck,CV, fresh 1/4-CPU comparison and target-permutation alignment are recorded. One T4 job completed; runtime explicitly stopped with141.438 GPU wall seconds per final stop record. Remote Torch2.14.1+cu130/Python 3.13.16/Tesla T4 and frozen weights SHA are retained.

**Reproducibility limit:** inherited triage_v12 lacks complete historical compact/canopy raw provenance; a complete raw rebuild is not demonstrated. Offline fitting/inference is self-contained. New GEE assets have explicit source/windows/masks/imputation scripts, and frozen encoder exactsource/weights/hashes are archived. Future upstream library/hardware changes can alter floating-point neural results. The feature table is the exact reusable frozen asset. Later acquisition windows permit retrospective screening, not forecasting before acquisition. No prospective clinical/pathogen confirmation is inferred from satellite condition signatures.

## Primary sources

- Tseng etal., [Lightweight, Pre-trained Transformers for Remote Sensing Timeseries](https://arxiv.org/abs/2304.14065), and [official NASA Harvest Presto](https://github.com/nasaharvest/presto): frozen multi-modal time-series encoder and documented masked-input convention. This motivates a representation control, not a disease model.
- [Harmonized Sentinel-2 SR catalogue](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED) and [CloudScore+ catalogue](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED): SR harmonization and quality covariates. Original20 m bands retain20 m information despite10 m sampling.
- [Landsat 8 C2 L2 catalogue](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC08_C02_T1_L2), [Landsat 9](https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_LC09_C02_T1_L2): ST scale, QA and unavailable-temperature limitations. Thermal observations are coarse stand context.
- Prokhorenkova etal., [CatBoost: unbiased boosting with categorical features](https://arxiv.org/abs/1706.09516), and [official ordered-boosting documentation](https://catboost.ai/en/docs/concepts/algorithm-main-stages_fighting-biases): prediction-shift control tested here as a shallow model-family alternative.
- [Official LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html) documents deterministic CPU settings and regularization. No published benchmark accuracy is transferred to this task.
- Roberts etal., [Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881), motivates structured holdouts. Publisher full text returned 403; no unavailable numerical findings are used. The exact block protocol is user-specified and audited locally.

Primary pages/source snapshots and access statuses are under report/literature. The web search tool returned HTTP 500; primary pages were retrieved directly with requests instead. No forbidden repository was accessed.
