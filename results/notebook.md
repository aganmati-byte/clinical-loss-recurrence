# Lab notebook (dated record of analyses and decisions)

| Date | Decision |
|---|---|
| 2026-11-17 | Exploratory analysis (L2) of simplification routes on the four datasets; hypotheses H1-H3 derived from it. |
| 2026-11-18 | Protocol L3 v3 locked (`protocols/PROTOCOL_LOCK_L3_V3_2026-11-18.json`). After pilot runs on three splits, one change before the full run: models eligible only if their validation alert rate is within 9-11%. |
| 2026-11-18 | Full run on 30 splits. Prespecified verdict: H1 direction robust but size reference-dependent, H2 not supported, H3 partially supported. |
| 2026-11-18 | Post hoc: H1/H2 repeated with an independent reference forest; across-training recurrence (ICC) analysis defined as exploratory. |
| 2026-11-19 | Bootstrap estimator corrected so that copies of the same split never form a pair; negative control by permutation added. |
| 2026-11-19 | SUPPORT2 timing audit: no in-hospital death before day 3; 138 of 2,360 deaths on day 3. |
| 2026-11-19 | ICC audit protocol drafted (coverage simulation, alternative estimator, resampling, weighting); to be archived before execution. |
| 2026-11-19 | ICC audit v1.3 executed (results/2026-11-19_ICC_AUDIT): contrasts positive under all estimators; two-level bootstrap is the only uniformly calibrated method (coverage >= 0.992); with it, 11/12 contrasts Holm p < 0.005 (PhysioNet 2012 shallower p = 0.018). |
