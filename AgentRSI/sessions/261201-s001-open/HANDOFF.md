# Session 261201-s001-open — Epoch 2

## State of play

`/app/submission` is the experimental **regime_selector** nominee. One shared source-prior ridge-logistic family, six interpretable controls selected from observed structure rather than estate-name branches. All labels equally trusted. **No statistically qualified promotion is established:** paired block-bootstrap confidence interval crosses zero; AirHitam top25 recall declines.

Official80m lift A/P/S **.107965/.385871/.263433**, composite **.252423**, delta Epoch2 incumbent **+.010978**; coords15-NN composite **.018251**. Noisy Epoch2 V query2 **.076838/.310407/.191463**, composite **.192902**, delta incumbent **+.014549**, coords **+.151601**. Palong scores are exactly incumbent; its noisy V delta+.004982 is noise. AirHitam's+.004767 V delta is noise-scale; Serting+.033899 is the clear point-estimate improvement. Do not compare these with Epoch1 V values.

Frozen10 whole-block assignments improve composite10/10; mean delta+.017646. AirHitam9/10 wins, mean+.012909; Palong exact tie; Serting10/10, mean+.040030. Conditional block-bootstrap composite95%[-.009757,+.029974]. Only33/19/9 labelled original blocks; repeated folds are dependent. Best uniform shrinkage composite.242846 vs selector.243734 on frozen10: profile advantage only+.000888.

Current U tails remain protected: AirHitam Spearman(score,-NDVI)=+.26835; z<-2.5 mean percentile85.04,91.67% topquarter;z<-3 mean86.98,100% topquarter. Incumbent was already safe on this split. Binary top25 recall A/P/S **40.63/84.13/70.37%** vs incumbent45.31/84.13/68.52%. Middle-inclusive recall40.63/77.78/68.52%. AirHitam majority capture remains unmet.

Final selfcheck and official CLI CV pass. Fresh4CPU~.2s/estate,~286MiB. Packaged source exactly matches verified query2 at1CPU for all U sets and15 official folds; Palong matches incumbent exactly. Cross-thread solver differences<=6e-5. Only non-base runtime pin threadpoolctl==3.8.0. Final runtime uses triage_v12,dino_sar,gee_quality; no network/GPU/raster access.

Five V queries used,10 remain. L4 startup failed; T4 frozen optical encoder succeeded,298.292GPU seconds used, VM explicitly stopped. Eight derived tables total~36.5MiB,7220 exact keys each,0NaNs/duplicates/forbidden names/symlinks. New terrain and dino_optical assets retained; neither used by final inference.

## What I tried

Entries are official80m A/P/S lift, composite; paired deltas and secondary metrics in report/experiments_paired.csv. Full100+ L-only recipes are exploratory controls, not independent confirmations. No estate-wise V grid.

| idea | A/P/S; composite | verdict and evidence |
| --- | --- | --- |
| supplied Epoch2 incumbent | .099725/.385871/.238740;.241445 | sole acceptance baseline; baseline_cv.txt |
| explicit initial profiles | .107965/.405463/.263433;.258954 | V Palong-.028840; reject; verifier/v01_profiles_v1.json |
| observable regime selector | .107965/.385871/.263433;.252423 | checkpoint, uncertain gain; v02, frozen_repeats, bootstrap |
| explicit NDVI derivative constraints | .109508/.405252/.262783;.259181 | V A/P negative, no balanced gain; query3 transcription/history |
| cloud-quality integration | .117918/.384613/.269581;.257371 | V A/P near-flat negative; no established improvement; v04 |
| compact AlphaEarth in weak regimes | .131599/.385871/.291382;.269617 | V AirHitam-.010613 despite L win; reject; v05 |
| strong protected core | .042547/.281239/.156340;.160042 | substantial loss; campaign_initial/configs |
| corrected legacy s009 offsets | .022351/.300705/.104124;.142393 | weaker all estates; reference009.log/results; union grid corrected, adaptive inner fold count |
| block-honest spatial evidence | .099032/.386918/.237695;.241215 | near-neutral; extensions.log; reject complexity |
| complete-block subagging | .073513/.382479/.222217;.226070 | lower effective label support; extensions.log; reject |
| source marginal-sign agreement | 0.106513/0.383074/0.244601;0.244729 | not robust; use exact signagree.log/official_summary.csv; reject |
| target-support weighting | .103355/.382467/.250216;.245346 | no gain over selector; campaign_round5.log |
| terrain weak | .109637/.385334/.266851;.253941 | tiny gain does not survive repeats/P non-degradation; terrain.log |
| optical DINO RGB60 joint | .096659/.380588/.278961;.252069 | single-estate gain, repeated losses; optical_models.log |
| optical bounded dual residual | .107156/.389164/.265704;.254008 | official tiny gain, repeated balanced gain absent; optical_residuals.log; no V |

Stand diagnostics are central: clustering ratios1.435/4.677/4.364; labelled NDVI SD.0155/.0344/.0252; historical height8.77/7.62/.75m. Selector: historical median height<2=>clip3,half context; else training NDVI SD<.022 and clustering<2.5=>clip3,linear geometry; else full incumbent topology. C=.15/source pooling/tail floor everywhere. Thresholds are exploratory proxies, not validated age boundaries. Conditional green/red coefficients are positive across estates despite marginal sign flips; hard marginal-sign source filtering loses useful conditional information.

## Dead ends

- Strong global ridge/context shrinkage, protected-core reconstruction and removal of pooling sacrifice useful contextual skill. Compact PCs can win L and lose V; never promote from L alone.
- Initial Palong spatial-only profile loses V materially. Do not perform estate-wise V threshold/C/feature-weight sweeps to repair it.
- Explicit partial-derivative constraints, optical p75 integration and reduced AlphaEarth rank do not establish a better balanced V result. Do not rehash to redraw noise.
- Frozen generic optical DINO RGB/NRG60/100m joint additions and bounded block-honest residuals do not improve consistently; no reason for another generic view/weight sweep without a new mechanism.
- Block averaging, local spatial-label residuals, terrain and target-support weighting show diminishing returns. Keep report results outside datasets.
- Removing the tail guard collapses AirHitam low-NDVI U priorities (z<-3 mean percentile48.75,20.4% topquarter) although the raw NDVI coefficient is negative. Collinear spectral predictors still reverse tails.
- Initial point-coordinate quadrants could split original blocks. Scores renamed quadpoint and excluded. Corrected whole-block quadrant/buffer evidence is authoritative; official80m/repeats/bootstrap never affected.
- Respect MainChecklist: no random CV, same-block pseudo-label leakage, weak-positive Middle target, generic SAR/MLP/DRO/clustering reruns without new mechanism. Label reliability is equal, not an explanation for domain differences.

## Open leads, ranked

1. Prospective block-level field inspection of low-NDVI and model-disagreement crowns with random controls. Distinguish infection from empty/young palms, soil mixture and registration; AirHitam tail has mostly Healthy labelled examples and majority capture remains unmet.
2. Obtain actual stand-age/management metadata and independent estate/year labels. Test selector thresholds prospectively; only9 labelled Serting blocks prevent strong uncertainty claims.
3. Improve top25 recall without worsening AP or tail inspection overhead. Require new mechanistic evidence, not V budget tuning; current AirHitam recall loss is material operationally.
4. Restore missing raw provenance for inherited consolidated canopy/crown/compact sources. Offline table/model refits are reproducible; a complete raw rebuild of carried triage_v12 is not demonstrated.
5. SAR/optical-specific pretrained representations could differ from generic RGB DINO, but only pursue with a distinct physical mechanism and honest regional/buffered validation. Existing optical/SAR view sweeps have diminishing returns.

## How to resume

Read REPORT.md, selection.json, regimes.csv, effective_profiles.csv and final checks. submission is readable production packaging; candidates/regime_selector is immutable V query2 source. packaging_equivalence.json proves semantic equivalence, so no cosmetic V rescore is needed. Do not overwrite the nominee with high-L/low-V compactAE.

```
agentrsi selfcheck --submission /app/submission
agentrsi cv --submission /app/submission
OPENBLAS_NUM_THREADS=1 python /app/research/campaign.py --models incumbent coords regime_selector --protocols official block160 quad buffer80 buffer160
OPENBLAS_NUM_THREADS=1 python /app/research/summarize.py
OPENBLAS_NUM_THREADS=1 python /app/research/uncertainty.py
```

common.py implements union-anchored original blocks, whole-block repeats/quadrants, buffers, tie-averaged inspection diagnostics. Existing NPZ cache avoids refitting; --force is available on common.evaluate if needed. Frozen assignments101–110 and bootstrap seed561203 are recorded; these are dependent label reuse, not a new test set. Final research/engine.py contains all frozen-config mechanisms; nomination script copies source, but extended residual candidates require their helper modules if ever staged. The selected runtime has no such extra helper dependency.

Reproduce new assets: datasets/terrain/extract.py with authorized GEE; dino_optical/extract_optical_chips.py then remote optical_gpu.py and compress_optical.py. Keep temporary mosaics/chips, metadata/PCA transforms and logs under research/report, not datasets. No active Colab VM. Follow returned tool metadata for GPU output paths; preparation input contains reflectance arrays only, never labels.

## Artifact index

- submission/: final pipeline.py,model_engine.py,requirements.txt,config.json; REGIME_PROFILES exposes six controls. candidates/regime_selector/: verified original; other decisive candidates frozen separately.
- report/REPORT.md,HANDOFF.md,selection.json: decision, uncertainty, limitations and hashes.
- report/experiments.csv,experiments_paired.csv,*_summary.csv,configs.json: all completed recipes and paired metrics; results/: cached OOF NPZ; quadpoint is excluded legacy diagnostic.
- report/verifier/: five actual query records/history; query3 per-estate values explicitly transcribed from the tool response, composite/hash independently in history.
- report/regimes.csv,marginal_signs.csv,baseline_coefficients.csv,regime_selector_coefficients.csv,effective_profiles.csv: observed-regime and collinearity evidence.
- report/frozen_repeats.csv,uniform_vs_profiles_frozen.csv,regime_selector_bootstrap.csv,bootstrap_method.json,fold_audit.csv: stability/uncertainty and0 shared-block verification.
- report/inspection_budgets.csv,error_diagnostics.csv,unlabelled_ranking.parquet,*tails.csv,tail_guard_ablation.csv: operational ranking and aligned4344 U predictions.
- report/final_selfcheck.txt,final_cv.txt,import_audit.json,dataset_audit.json,fresh_subprocess_contract.json,packaging_equivalence.json,palong_incumbent_equivalence.json: final contract evidence.
- report/figures/: exported inspection/tail PNG/PDF; literature/: directly fetched primary pages/metadata; provenance/dino_optical/: GPU metadata, hashes, training-free union PCA transforms and pixel-support audit.
- datasets/: original six assets plus terrain7220×14 and dino_optical7220×131, tables/manifests/extraction scripts only. No report CSVs/risks/models archived there.
- research/: common/campaign/engine, experiments, extraction, GPU, bootstrap, summaries/plots/report writer, audits and reproduction entrypoints. New preparation intermediates remain outside datasets.
