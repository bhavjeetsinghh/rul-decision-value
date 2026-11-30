# Accurate is not cheapest: decision-based evaluation of RUL models

Code, data and results for the manuscript *"Accurate is not cheapest: a decision-based evaluation of
remaining-useful-life models, cost-sensitive quantile training and SHAP explanations for predictive maintenance"*
(B. S. Hora). Running `./run_all.sh` regenerates every number, table and figure in the paper.

**About this repository.** The study protocol (`PROTOCOL.md`) was written on 15 November 2026, before any model was
trained. The original analysis files were lost before submission, so the code was re-implemented from the protocol
on 25 November 2026 and re-run. All results in `results/` and in the manuscript come from this re-implementation.
Departures from the protocol are listed in its amendment log.

## Contents
* `src/rul_lib.py`: causal features, RUL models (ridge, LightGBM, LightGBM quantile), maintenance policies and cost rate
* `src/predict.py`: test-set predictions plus outer and inner cross-validated predictions
* `src/decide.py`: nested-CV maintenance decisions, cost rates, paired stratified bootstrap and sensitivity analyses (Tables 2-3)
* `src/explain.py`: TreeSHAP in the region with true RUL <= 50 and the sensor shares of the label-free indicator D
* `src/bearings.py`: leave-one-bearing-out transfer check on 33 failed bearings (Table 5)
* `src/report.py`: Tables 1 and 4 and Figures 1-4
* `src/cmapss_lib.py`, `src/p3lib.py`: label-free indicator D and hysteresis alarm
* `results/`: predictions (`preds/`), `decisions.json`, `shap.json`, `bearings.json`, `tables.json`, per-engine outcomes
* `figures/`: Figures 1-4 (PDF and 300-dpi PNG)

## Data
NASA C-MAPSS FD001-FD004 (Saxena et al., 2008) in `data/CMAPSSData`; pooled bearing series (IMS, XJTU-SY,
FEMTO/PRONOSTIA) in `data/bearings_pooled.csv`. All are public datasets.

## Run
```
pip install numpy pandas scipy scikit-learn lightgbm shap matplotlib
./run_all.sh
```
Tested with Python 3.13, LightGBM 4.7.0, SHAP 0.54.1, scikit-learn 1.9.1. On two CPU cores the full run takes about
two hours; `predict.py` skips prediction files that already exist.

## License
MIT (see `LICENSE`).
