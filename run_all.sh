#!/usr/bin/env bash
# Reproduces every number of the paper. Order: predictions -> decisions -> SHAP -> bearing check.
set -euo pipefail
cd "$(dirname "$0")/src"
python predict.py ../data/CMAPSSData ../results R G Q0.2 Q0.1 Q0.3
python decide.py ../data/CMAPSSData ../results
python explain.py ../data/CMAPSSData ../results
python bearings.py ../data/bearings_pooled.csv ../results
python report.py ../data/CMAPSSData ../results ../figures
