# 2026-11-19 — Audit of the across-training recurrence (ICC) analysis

Protocol: `doc/ICC_AUDIT_PROTOCOL_v1.3.md` (frozen 2026-11-19 17:39 UTC, SHA-256 34ef96b15706c2334ee477777f40c5003eca5f8fb448354caf4d6ef3e839b1fe), before execution.
Code: `src/icc_audit/` (run_real.py for B-D, sim.py for A, summarize.py). Input: per-split predictions of 2026-11-18_L3_V3_FULL (not stored here).

Files: S8_real_by_route.csv (20 route values, estimators B1, B1-exact, B2, B3, D, three bootstraps), S8_real_contrasts.csv (12 contrasts,
Holm-adjusted p for each estimator and bootstrap), S8_real_strata.csv (n_i strata), S8_coverage_raw.csv and S8_coverage_long.csv (simulation A:
64 scenario-pairs x 1000 simulations).

Summary (all outcomes reported):
- The 20 original values are reproduced exactly. The 12 contrasts with retraining are positive under all five estimators.
- Split and cluster bootstraps: 12/12 contrasts Holm p < 0.005. Two-level bootstrap: 11/12 (PhysioNet 2012, shallower trees: p = 0.018); all 12 two-level 95% intervals exclude zero.
- Attenuation by more than half: Diabetes 130, four clinical variables, with ICC(1) ANOVA (0.033 vs 0.099) and equal-instance weighting (0.039).
- Strata of n_i: 36/36 contrasts positive, 31/36 intervals above zero.
- Simulation A: |bias| <= 0.017. Two-level bootstrap: coverage 0.992-1.000 for all quantities (adequate, conservative). Split bootstrap: differences 59/64 adequate (min 0.894), retraining ICCs 64/64, route ICCs 50/64 (under-coverage down to 0.850 when the true ICC is 0.50 in the smaller datasets). Cluster bootstrap: 0.886-0.957.
- Decision: the two-level bootstrap is the only method adequately calibrated in all scenarios; inference on the ICC contrasts is reported with it. Rule 6 (no calibrated method) is not triggered.
