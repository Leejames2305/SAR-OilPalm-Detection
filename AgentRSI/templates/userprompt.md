## User Prompt (Manual Researcher Observations & Guidance for Epoch 2 `s002`)

> **Note:** This section is a **manual user prompt** written directly by the researcher (not an automated handoff). It reflects **user-side observations** from reviewing Epoch 2 `261201-s001-open` and sets the high-ambition priorities for `261201-s002-open`. Verify every hypothesis empirically on Epoch 2's `L_labelled.csv`, `unlabelled.csv`, and M7 `V`.

### Strategic Reality Check After `261201-s001-open`

- `261201-s001-open` validated an important domain insight: the three estates genuinely sit in distinct **observable stand regimes** (notably historical median canopy height `8.77 m` on `AirHitam`, `7.62 m` on `Palong`, and `0.75 m` on `Serting`, alongside `1.44×` vs `4.68×` / `4.36×` clustering and `0.0155` vs `0.0344` / `0.0252` `NDVI` SD), and its `regime_selector` nudged Epoch 2 `V` to `+0.1889` (`+0.0105` vs Epoch 2 incumbent `s016` `+0.1784`).
- **However, `261201-s001-open` was NOT promoted.** Because Epoch 2's starting incumbent (`261127-s016-open`) is already a strong multi-source model, small hyperparameter tweaks on the exact same `s016` ridge-logistic feature set (`triage_v12`, `dino_sar`, `gee_quality`) only moved composite `V` by ~`+0.01` — far short of a decisive, statistically clear leap across **at least two estates**.
- **Goal for `261201-s002-open`:** Push boldly beyond incremental tweaks! Focus **primarily on genuinely new discriminative signals and modeling mechanisms (Priority 1)**, while also unlocking the **full unused headroom of per-estate / stand-regime hyperparameter profiles (Priority 2)**.

---

### Priority 1 (Primary Emphasis): Genuinely New Signals & Modeling Mechanisms

To break well above `s016` across multiple estates, explore orthogonal information and model families that the current linear `triage_v12 + dino_sar` ridge-logistic pipeline cannot capture:

1. **Multi-temporal canopy decline & stand-dynamics trajectories (GEE — `agentrsi gcp-init`):**
   - Chronic oil-palm disease (*Ganoderma* / basal stem rot) causes **progressive multi-season / multi-year frond thinning**, whereas static young palms, canopy gaps, or soil backgrounds have different temporal signatures (e.g., young `Serting` palms grow greener over years, while diseased mature crowns in `AirHitam`/`Palong` decline relative to immediate neighbors).
   - Inspect what temporal span is already in `/app/datasets/alphaearth/` (`387` cols) and `/app/datasets/triage_v12/`, then extract **genuinely new temporal dynamics** for all `7,220` trees:
     - **Multi-year Sentinel-2 (`COPERNICUS/S2_SR_HARMONIZED`) stress & local-contrast trajectories** (e.g., 2021–2026 seasonal/annual crown-minus-neighborhood `NDVI`/`NDRE`/`NDMI`/`NBR` slopes, progressive decline acceleration, recent-vs-historical anomaly, and dry-vs-wet-season stress sensitivity — always remembering baseline 04.00+ harmonisation!).
     - **Multi-year AlphaEarth embedding drift / velocity (`2021→2025` or year-over-year local-contrast change vectors)** if multiple years exist or can be sampled from `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` — testing whether **temporal embedding change relative to neighborhood** separates active disease progression from static stand-age/soil differences!
     - **Higher-resolution optical / multi-temporal SAR checks on GEE:** Check whether **4.77 m Planet/NICFI tropical basemaps** (`projects/planet-nicfi/assets/basemaps/asia` or equivalent accessible collections on the SA) or **multi-year `COPERNICUS/S1_GRD` C-band ascending/descending seasonal change** are accessible via `agentrsi gcp-init` — 4.77 m imagery resolves individual ~9 m palm crowns far more sharply than 10 m Sentinel-2!
   - **Under-exploited local ALOS-2 L-band polarimetric change (`/app/rasters/`):** Check whether multi-date (`261014` vs `260610`) **Yamaguchi dB (`Pd, Pv, Ps, Pc`) and Cloude–Pottier (`H, A, alpha`) crown-vs-neighborhood structural change** (remember Yamaguchi GeoTIFFs are in **dB** — never mask `<= 0`!) captures sub-canopy structural degradation missed by optical indices, especially on dense closed-canopy `AirHitam`.

2. **Move beyond pure linear ridge-logistic — explore unified nonlinear, interaction, or semi-supervised architectures:**
   - Both `s016` and `s001` are strictly linear `LogisticRegression` models. Linear fits cannot naturally model **stand-regime × spectral/temporal interactions** (e.g., `canopy_height × NDVI_slope × SAR_change` or non-additive multi-sensor confirmation).
   - Within **ONE unified model family shared across all three estates**, explore genuinely distinct mechanisms:
     - **Regularized nonlinear tree / kernel / neural hybrids:** e.g., shallow, strongly regularized **GBDT (`lightgbm`, `xgboost`, `HistGradientBoosting`)** with monotone/depth/colsample constraints, **calibrated RBF/Nyström kernel or small residual MLP** (you can use remote Colab GPU `T4`/`L4` for heavy representation learning or hyperparameter/ablation sweeps, saving leak-free features or fast CPU-only offline inference for `/app/submission/`!), or **block-honest stacked/blended linear + nonlinear hybrids** where the nonlinear branch captures genuine cross-sensor interactions.
     - **Principled `Middle`-class ordinal / multi-task or transductive representation learning:** Prior dead ends showed treating `Middle` as a naive weak positive fails; instead, test whether **ordinal ranking** (`Healthy < Middle < Unhealthy`), **3-class multinomial / cumulative-link** auxiliary loss (where `Middle` is present), or **label-free graph/manifold smoothing over the full `L ∪ U` feature graph** (strictly block-honest on CV!) improves ranking across estates.
   - Remember: any non-base PyPI package imported by `/app/submission/pipeline.py` (such as `lightgbm` or `xgboost`) MUST be exact-pinned (`pkg==x.y.z`) in `/app/submission/requirements.txt` and pass `agentrsi selfcheck`.

---

### Priority 2 (Complementary Lever): Unlock Deeper Per-Estate / Stand-Regime Hyperparameter Profiles

- In `261201-s001-open`, `REGIME_PROFILES` only varied `clip`, `poly`, and `context_weight`, while leaving **`C = 0.15`**, **`pool = "all"`**, **per-block feature weights (`optical`, `canopy`, `alphaearth`, `dino_sar`, plus any new `temporal`/`SAR-change` blocks)**, and **`Palong`** completely unchanged from `s016`!
- Keep the **Epoch 2 unified-pipeline rule** (same feature pipeline and model family across all three estates — never disparate architectures per estate), but actually use the **full expressiveness of bounded per-estate / per-regime hyperparameter profiles**:
  - Allow each regime/estate profile to genuinely differentiate **regularization strength** (`C`, tree depth / `min_child_samples`, or L2 weight), **per-block shrinkage multipliers** (e.g., upweighting temporal/physical signals vs static spatial/texture blocks on mature closed-canopy `AirHitam`, downweighting historical 2018–2020 canopy height on replanted `Serting`, and optimizing rich multi-sensor capacity on `Palong` instead of leaving `Palong` frozen at `s016`!), and **cross-estate pooling weight** (`pool_weight` rather than binary all/none).
  - Ground every profile choice in observable `L`/`unlabelled.csv` stand diagnostics and union-anchored 80 m spatial CV (so future management stand-age metadata can plug cleanly into the same regime framework).

---

### Guardrails & Operational Discipline

- **Do NOT repeat `s001` or Epoch 1 dead ends** without a genuinely new mechanism: skip `terrain`-only tweaks, generic RGB optical DINOv2 chip sweeps, block subagging, hard marginal-sign source filtering, and cosmetic weight tweaks on `s016`.
- **Anti-V-overfitting discipline:** Do **not** run per-estate coordinate-ascent sweeps against M7 `score_v`. Validate every new feature family, model family, and regime profile on Epoch 2 `L` union-anchored 80 m spatial CV + repeated whole-block splits + coarser spatial holdouts, and reserve your `15` M7 `score_v` queries for clean, whole-pipeline architectural milestones.
- **Maintain `unlabelled.csv` tail-safety & dataset hygiene:** Verify positive `Spearman(score, -NDVI)` and sane extreme-low-`NDVI` tail percentiles on `AirHitam` `unlabelled.csv` before shipping, keep `/app/datasets/` strictly to feature tables (`features.parquet`), `MANIFEST.md`, and extraction scripts (`<= 128 MB` total — no report/summary CSVs under `/app/datasets/`), and stop any Colab VM before finishing.
