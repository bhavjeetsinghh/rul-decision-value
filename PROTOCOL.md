# Paper 5 protocol: does better remaining-useful-life prediction lower maintenance cost?

Fixed 2026-11-15, before any model in this study was trained or evaluated. Only file row counts, unit counts and
the agreement of the downloaded C-MAPSS training files with the copy used in paper 4 were checked.
Everything below is reported whatever the results; departures from this protocol will be listed in an amendment log at the end.

## Questions
Machine-learning remaining-useful-life (RUL) models are usually compared by prediction error (RMSE, PHM08 score).
Maintenance decisions, however, are made with a threshold on the prediction. This study asks:
- Q1 Does the RUL model with the lowest prediction error also give the lowest maintenance cost?
- Q2 Does a cost-sensitive (conservative, lower-quantile) RUL model cost less than the mean-error model when both are used with a tuned decision threshold?
- Q3 Do RUL policies cost less than a label-free hysteresis alarm (paper 4) and than optimal age replacement, and how much of the gap to a perfect-information policy does each close?
- Q4 (descriptive) Which sensors drive the predictions in the decision-relevant region (true RUL <= 50 cycles), measured with SHAP, and do they agree with the sensors that dominate the label-free health indicator?

## Data
NASA C-MAPSS FD001-FD004 (Saxena, Goebel, Simon & Eklund, 2008).
Training sets: 709 engines run to failure (100, 260, 100, 249). Official test sets: 707 truncated trajectories with true RUL (100, 259, 100, 248).
Sensors: the 14 non-constant sensors 2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21.
Operating regime: FD001/FD003 one regime; FD002/FD004 regime = operational setting 1 rounded to the nearest integer (six regimes).

## Features (causal: only data up to the current cycle)
1. Regime normalization: per subset, regime and sensor, mean and sd over all cycles of the engines in the training data of that fit (training fold or full training set); readings standardized with these.
2. For each normalized sensor: current value, mean over the last 10 cycles, mean over the last 30 cycles, least-squares slope over the last 30 cycles (fewer cycles at the start: whatever is available, slope 0 with one cycle).
3. Cycle number (time in service).
56 + 1 = 57 features.
Target: RUL = last cycle - current cycle, capped at 125 cycles (piecewise-linear target common in the literature).

## Models (hyperparameters fixed here; no tuning)
- R Ridge regression (alpha = 1) on standardized features.
- G LightGBM regression, squared loss: 400 trees, learning rate 0.03, 31 leaves, min 50 samples per leaf, row and column subsample 0.8 (bagging every tree), seed 0.
- Q Cost-sensitive LightGBM: same settings, quantile loss at alpha = 0.2 (predicts a conservative lower quantile of RUL).
Sensitivity: Q at alpha = 0.1 and 0.3.
One model per subset (standard practice).

## Evaluation 1: prediction accuracy (official test sets)
Train on the full training set of each subset; predict RUL at the last cycle of each test engine.
RMSE against the true RUL (as given) and the PHM08 score S = sum(exp(-d/13) - 1 for d < 0; exp(d/10) - 1 for d >= 0), d = predicted - true.
Also RMSE and score of each model's predictions over all cycles of out-of-fold training engines with true RUL <= 125 (to tie accuracy to the decision evaluation).

## Evaluation 2: maintenance decisions (training trajectories, nested cross-validation)
Test trajectories end before failure, so decisions are evaluated on the 709 complete training trajectories.
Outer loop: within each subset, 5-fold cross-validation grouped by engine (engines shuffled with seed 0).
For each outer fold the model is trained on the other four folds and predicts every cycle of the held-out engines.
Decision thresholds are chosen without the held-out engines: inner 5-fold grouped cross-validation on the outer training engines
gives out-of-fold predictions for them, and the threshold with the lowest cost rate on those predictions is applied to the held-out fold.

Maintenance model. Decisions may be taken from cycle 61 (same monitoring start as paper 4). A policy triggers at cycle t*.
Replacement takes place L cycles later (planning lead time, L = 10; sensitivity L = 0 and 20).
If the engine's life <= t* + L, or there is no trigger, the engine fails: cost Cf, cycle length = life.
Otherwise preventive replacement at t* + L: cost Cp, cycle length = t* + L.
Cost rate (renewal-reward) = sum of costs / sum of cycle lengths over engines, per subset and pooled over subsets.
Cp = 1, Cf = 6 (ratio as paper 4, 88,000/14,500 = 6.07); sensitivity Cf = 3, 10, 20.

Policies:
- RTF run to failure.
- AGE replace at age T (T chosen on the outer training engines; grid 61..400 cycles).
- ALARM paper 4 rule: label-free health indicator D (RMS of 14 baseline z-scores), hysteresis M4 at c = 2.0, trigger at the first alarm. Untuned (exactly paper 4).
- ALARM-T same rule with c chosen on the outer training engines (grid 1.25, 1.50, ..., 4.00).
- RUL-R, RUL-G, RUL-Q trigger at the first cycle with predicted RUL <= tau for 3 consecutive cycles; tau chosen by inner cross-validation (grid 1..80 cycles).
- ORACLE trigger at life - L - 1 (perfect RUL; lower bound on cost).
Outcomes per policy: cost rate, failures, mean wasted life of preventive replacements (cycles), fraction of the RTF-to-ORACLE cost gap closed.
Uncertainty: paired bootstrap over engines (2,000 resamples, stratified by subset) for differences in pooled cost rate between policies (thresholds held fixed).

Answers:
- Q1 compares the ranking of R, G, Q by test RMSE with their ranking by pooled cost rate.
- Q2 compares RUL-Q with RUL-G (cost rate and failures; bootstrap CI of the difference).
- Q3 compares RUL-G and RUL-Q with ALARM, ALARM-T and AGE (bootstrap CIs) and reports the gap closed.
No hypothesis direction is assumed; the answer is whatever the data show.

## Evaluation 3: explanations (SHAP)
TreeSHAP for model G trained on each full training set, computed on a sample of up to 5,000 training cycles with true RUL <= 50 (seed 0).
Report mean |SHAP| per feature and aggregated per sensor (sum over its four features) and for cycle number.
Compare the top-5 sensors with the sensors that contribute most to the label-free indicator D at failure (mean z^2 share over the last 10 cycles).

## Secondary: bearings (check of transfer to a different system)
33 failed bearings (IMS, XJTU-SY, FEMTO; pooled series from paper 2). Leave-one-bearing-out.
Features per snapshot and axis: RMS and kurtosis relative to the bearing's baseline (snapshots 11-60), their means over the last 10 and 30 snapshots and slope over the last 30; worst axis of each feature (max over axes).
Target: remaining fraction of life (0-1). Model G and Q (alpha 0.2), same settings.
Policy: trigger when predicted remaining fraction <= tau (tau chosen on the 32 training bearings by inner cross-validation over a grid 0.01..0.30; see amendment A1), 3 consecutive snapshots, from snapshot 61; lead L = 1% of life.
Compared with the paper 3 hysteresis alarm (RMS ratio 1.2, off 1.1, first alarm) and ORACLE, Cf/Cp = 6, cost rate in fraction-of-life units.

## Amendment log
- A1 (before the bearing analysis was run): the inner loop of the bearing check uses 5-fold cross-validation on the 32 training bearings (bearings assigned to folds in a fixed order) instead of leave-one-out, to limit computing time.
