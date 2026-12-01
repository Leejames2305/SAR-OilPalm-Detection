## User Prompt (Manual Researcher Observations & Guidance)

> **Note:** This section is a **manual user prompt** written directly by the researcher (not an automated handoff). It shares user-side observations from reviewing `261201-s002-open` as light guidance — treat these as leads to investigate and test empirically on Epoch 2's `L_labelled.csv`, `unlabelled.csv`, and M7 `V`, rather than rigid prescriptions.

### Observations From `261201-s002-open`

`261201-s002-open` was a very encouraging step forward: pairing multi-year `temporal_optical` features with a unified `LightGBM + ridge` hybrid and bounded stand-regime profiles pushed composite `V` to `+0.1991` (`+0.0207` over Epoch 2 incumbent `s016`), with strong `V` gains on both `AirHitam` (`+0.1084`) and `Serting` (`+0.1995`) and healthy `AirHitam` tail safety (`Spearman(score, -NDVI) = +0.466`). However, it was still **not promoted**, and two patterns in `s002`'s own `L`/`V` diagnostics stand out:

1. **`Palong` regression and paired-block variance:**
   - While `AirHitam` and `Serting` climbed nicely on `V`, `Palong` dipped slightly below incumbent (`-0.0161` on `V`) with wide block-to-block uncertainty (`V` paired CI `[-0.072, +0.056]`), and the overall paired block-bootstrap interval on `L` also crossed zero.
   - It is worth investigating *why* the current nonlinear branch / profile choice behaves noisily on `context_rich` stands like `Palong` — and whether a more stable hybrid balance, cleaner regularization, or better calibration can hold (or improve) `Palong` while narrowing paired-block variance across all three estates.

2. **Regime-dependent behavior of `temporal_optical`:**
   - In `s002`'s locked `V7 − V9` ablation, `temporal_optical` appeared to help `Palong` (`+0.0258` V) and `Serting` (`+0.0115` V) while slightly hurting `AirHitam` (`-0.0207` V).
   - That asymmetry is an interesting clue: multi-year optical dynamics may interact differently with mature closed canopies (`AirHitam`) versus younger or more heterogeneous stands (`Serting`, `Palong`). Exploring how temporal signal is represented, filtered, or weighted across stand regimes — alongside any fresh ideas you see in the data — could help lift all three estates together rather than trading them off.

### Direction for This Run

You have full research freedom from `261201-s002-open` (note that dead-end `s002` feature tables were trimmed from `/app/datasets/` so you have plenty of headroom under `128 MB` alongside the 7 retained tables including `temporal_optical`). Keep the unified-pipeline + bounded-profile discipline, validate ideas thoroughly on Epoch 2 `L` spatial CV and repeated blocks before spending M7 `score_v` queries (no per-estate `V` sweeps), and aim for a clean, low-variance improvement over `/app/incumbent/` across all three estates.
