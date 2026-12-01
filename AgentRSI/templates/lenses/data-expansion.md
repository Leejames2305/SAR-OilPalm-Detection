## Focus Lens: Data Expansion (New Covariates & Representations)

Prioritize expanding the feature space with **genuinely new**, leak-free per-tree covariates for all `7,220` `(estate, Long, Lat)` rows under `/app/datasets/<name>/features.parquet` (keeping total `/app/datasets/` under `128 MB` for automatic carry-over):

1. **Audit existing `/app/datasets/` first (zero duplication):** Inspect every existing table and `MANIFEST.md` under `/app/datasets/` plus `/app/prior/prev_HANDOFF.md` so you never re-extract already-available optical, canopy, SAR, or embedding tables.
2. **Target genuine information gaps via Google Earth Engine (`agentrsi gcp-init`) or raw `/app/rasters/`:**
   - Look for orthogonal physical, structural, phenological, or higher-resolution signals not already captured in `/app/datasets/` (remember Sentinel-2 `COPERNICUS/S2_SR_HARMONIZED` baseline 04.00+ DN harmonisation and that local ALOS-2 Yamaguchi GeoTIFFs are stored in signed dB).
   - Batch-sample all three estates uniformly with exact `(estate, Long, Lat)` keys, zero NaNs, and zero leakage of labels or spatial split structure.
3. **Evaluation & modeling:** Save `features.parquet`, `MANIFEST.md` (exact source/collection IDs, acquisition windows, band formulas, masking/preprocessing, NaN summary), and the reproducible extraction script under `/app/datasets/<name>/`. For every new feature family, test paired 80 m spatial-block CV lift (`agentrsi cv`), repeated whole-block stability, and coarser spatial holdouts against both `/app/incumbent/` and the coordinates-only baseline across all three estates, keeping any non-base PyPI imports pinned in `/app/submission/requirements.txt`.
