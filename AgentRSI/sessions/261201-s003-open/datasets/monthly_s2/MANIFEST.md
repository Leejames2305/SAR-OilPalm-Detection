# Monthly optical time series for frozen encoder

Source: COPERNICUS/S2_SR_HARMONIZED and GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED. 24 calendar months October 2024–September 2026, ten SR bands B2/B3/B4/B5/B6/B7/B8/B8A/B11/B12 scaled by 10000. SCL 4–7 kept; cs_cdf >= .65 monthly median; fallback monthly SCL median then +/-45 days SCL median. Remaining missing observations are linearly interpolated along time per tree, endpoints carried; covariate-only estate/month median as final fallback. Strict-quality monthly nobs counts preserved with zero for no observation. Original 20m bands retain 20m support. reduceRegions(mean), EPSG32648 at 10m, point support. No labels, target statistics, coordinate rounding or train/test-dependent transformations.

7220 exact estate/Long/Lat keys; 267 columns; zero duplicate keys/NaNs/nonfinite values/forbidden names. Missing-before-imputation diagnostics and extraction shards live under /app/report/provenance/monthly_s2. Reproduce extract.py with authorized GEE access. Dates support retrospective screening after September2026.

Primary source: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
