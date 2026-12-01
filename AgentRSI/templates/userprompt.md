## User Prompt (Manual Researcher Observations & Guidance)

> **Note:** This section is a **manual user prompt** written directly by the researcher (not an automated handoff). It shares user-side observations from comparing `261201-s002-open` and `261201-s003-open` as light guidance — treat these as leads to investigate and test empirically on Epoch 2's `L_labelled.csv`, `unlabelled.csv`, and M7 `V`, while keeping full freedom to explore your own hypotheses.

### Observations Comparing `s002` and `s003`

Looking side-by-side at `261201-s002-open` (staged under `/app/prior/ref_sessions/261201-s002-open/`) and `261201-s003-open` (`/app/prior/prev_submission/`), both runs made real progress on Epoch 2 — yet neither has been promoted, and their complementary strengths stand out clearly on `L` and `V`:

1. **`s003`'s bounded `tanh` trust-region solved `Palong`'s instability and tightened paired uncertainty — at the cost of damping `Serting` and `AirHitam`:**
   - On `V`, `s003` lifted `Palong` right back onto the incumbent (`+0.3055` vs `s002`'s `-0.0161` dip), narrowed `Palong`'s paired-block CI sharply (`[-0.020, +0.031]` vs `[-0.072, +0.056]`), and pushed the composite `V` bootstrap lower bound strictly above zero (`+0.0015`) with all three estates improving (`3/3`).
   - At the same time, compared with `s002`, `s003` surrendered noticeable `V` upside on both `Serting` (`+0.1995 → +0.1805`, `-0.019`) and `AirHitam` (`+0.1084 → +0.0985`, `-0.010`).

2. **A subtle clue noted in `s003`'s own `HANDOFF.md`:**
   - `s003` computed its trust-region weight `w = 1 / max(1, E / 3)` using **in-sample** training top-decile enrichment `E` of the anchor, and candidly noted that *"in-sample `E` can be wrongly confident."*
   - On estates with fewer labelled blocks or higher in-sample anchor optimism (like `Serting`), an overconfident *in-sample* `E` shrinks `w` tightly and may choke off legitimate improvements from the adapted hybrid — whereas on genuinely high-skill estates (like `Palong`), a tighter trust-region around the anchor is genuinely protective.
   - It looks well worth investigating **out-of-fold (block-disjoint) anchor confidence** (e.g., `E_oof`, OOF AP lift, or regime-dependent trust-region radius) — or alternative low-variance calibration / blending mechanisms — to see whether you can **keep `s003`'s tight, stable `Palong` behavior while recovering (or surpassing) `s002`'s `Serting` and `AirHitam` upside!**

3. **Room to push beyond pure blending if you spot new signal:**
   - Feel free to also inspect *where* the remaining ranking headroom lives on `AirHitam`, `Palong`, and `Serting` — whether through cleaner profile parameterization, better use of `temporal_optical` across regimes, or any genuinely fresh covariate/modeling mechanism you uncover (dead-end `s003` tables were trimmed so `/app/datasets/` is back down to `39 MB` across the 7 core tables).

Keep the unified-pipeline + bounded-profile discipline, validate cleanly on Epoch 2 `L` spatial CV and repeated whole-block splits before spending M7 `score_v` queries (no per-estate `V` sweeps), and preserve `AirHitam` `unlabelled.csv` tail safety.
