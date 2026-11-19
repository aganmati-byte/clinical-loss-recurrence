# ICC audit protocol — v1.3

Frozen on 2026-11-19, before any audit result was computed.

**Status of this document.** The across-training recurrence (ICC) analysis was defined after the prespecified
analyses, and its results are already known (results/2026-11-18_MANUSCRIPT_OUTPUTS/TABLE_5_icc_recurrence_exploratory.csv).
This protocol is not a prespecification of the ICC analysis. It is a protocol, fixed before execution, for an audit of
the calibration and sensitivity of that analysis.

**Data.** results of `L3_ROUTES_20261118_V3_FULL` (per-split predictions), unchanged. No model is retrained and no method is
selected on the basis of the audit outcomes. Detected positives: test instances with y = 1 flagged by the reference forest
(`T|ref`). Losses: `T|thin16|A`, `T|re1` (retraining), `T|shallower|A`, `T|feat|A`, `T|logistic|A`. Margin: independent
forest margin `U|margin` (primary margin of the article).

## Precheck (done before freezing; descriptive)

Number of splits in which each positive instance was a detected positive (n_i): instances with n_i >= 2 are
2,606 (Diabetes 130), 835 (SUPPORT2), 499 (PhysioNet 2012), 1,367 (GUSTO-I); ordered within-instance pairs 73,958,
23,096, 12,760, 41,224.

## A. Coverage simulation

- Arms: for each dataset, the route arms fewer trees (16), shallower trees, four clinical variables and logistic
  regression, each paired with the retraining arm: 16 route-retraining pairs, which include the 12 contrasts of the
  article and the 20 route ICCs.
- Structure kept fixed: the observed (instance, split) cells of detected positives.
- Base probabilities: fitted probabilities e_is of the residual model (cubic spline of the margin, 6 knots, plus split
  indicators) of each arm on the real data.
- Data generation: loss_is ~ Bernoulli(expit(logit(e_is) + b_i)), with instance effects (b_i^route, b_i^retrain)
  bivariate normal, standard deviations tau_route and tau_retrain, correlation 0.5 between the two arms.
- Scenarios (route target, retraining target): (0, 0) and (0.05, 0.05) [null contrasts]; (0.20, 0.05) and
  (0.50, 0.05) [non-zero contrasts].
- Calibration: tau calibrated separately for each arm and target by bisection, so that the observable-scale truth equals
  the target. Truth = the estimator applied to a synthetic population of 50 times the instances (instances resampled with
  their split structure, new instance effects); truth and its Monte Carlo standard error computed from 3 independent
  populations; target 0 uses tau = 0.
- In each simulation the full pipeline is rerun: residual model refitted, residuals, normalization, bootstraps.
  The residual model is fitted by exact penalized IRLS (same objective as the original scikit-learn fit, C = 100).
- 1000 simulations per scenario and pair; 500 resamples per bootstrap; three bootstraps (defined in C).
- Reported: bias, coverage of the 95% percentile intervals, mean width, Monte Carlo standard error of coverage, for each
  route ICC and each route-minus-retraining difference.
- Coverage >= 0.925: adequate; 0.900-0.925: warning, reported as such; < 0.900: not validated.
- Scope: conditional on the observed splits and detections; does not cover the variability of the reference forest or of
  retraining on overlapping training sets.

## B. Normalization and estimator (real data)

- B1 (primary, unchanged): sum of cross-split residual products / number of ordered cross-split pairs, divided by
  p(1 - p), p = overall loss rate. Computed with the original code (scikit-learn residual model, default tolerance).
- B1-exact: same formula with the exact IRLS fit (checks the effect of optimizer tolerance).
- B2: same numerator, divided by the mean squared residual over all detected-positive observations.
- B3 (secondary): one-way ANOVA ICC(1) on the residuals of instances with n_i >= 2, unequal cluster sizes with
  n0 = (N - sum n_i^2 / N) / (k - 1). Not equivalent to B1 for unbalanced binary data.
- Reported for each: the 20 route values and the direction of the 12 route-minus-retraining contrasts; for B1-exact and B2,
  split-bootstrap intervals and Holm-adjusted p-values (12 tests, normal approximation, as in the article).

## C. Uncertainty (real data)

- Split bootstrap (original): multiplicity w_s of each of the 30 splits; only pairs of observations from different
  original splits enter, with weight w_s w_s'; copies of the same split never form a pair.
- Cluster bootstrap: clusters resampled with replacement, multiplicity v_c applied to all instances of the cluster.
  Clusters are patients in Diabetes 130 (patient_nbr, mapped exactly from the source file), instances elsewhere.
  Pairs remain within an instance, so no artificial pair is created.
- Two-level bootstrap: product of independent split and cluster multiplicities.
- Paired contrasts: identical resampling weights for the route and the retraining arm.
- 1000 resamples per method; 95% percentile intervals; residuals not refitted within resamples (as in the article).
- Intervals of a method are presented as validated only if A shows adequate coverage for that method.

## D. Weighting (real data)

- Pair-weighted (B1) versus equal-instance-weighted: mean over instances with n_i >= 2 of the instance's mean cross-split
  residual product, divided by p(1 - p).
- Strata of n_i: 2-3, 4-6, >= 7 (estimator B1 within each stratum, p of the stratum).
- Split-bootstrap intervals (1000 resamples) for the contrasts with retraining.

## Decision rules

1. Report all audit outcomes, including negative ones.
2. Keep the original estimates (B1, split bootstrap) as the primary results; all other quantities are sensitivity analyses.
3. A wider interval is not assumed to be valid.
4. Report any reversal of a contrast, any loss of significance at Holm-adjusted p < 0.005, and any attenuation of a
   contrast by more than half.
5. Use the same Holm correction (12 tests) for alternative inferential analyses.
6. If no uncertainty method is adequately calibrated in A, report the ICC inference as unvalidated and weaken the abstract
   and conclusions accordingly.

Seeds: 20261119 (audit B-D), 20261120 (simulations).
