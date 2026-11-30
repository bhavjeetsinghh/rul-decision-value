"""Train every RUL model of the protocol and store predictions.
   test:  model trained on the full training set, prediction at the last cycle of each official test engine
   outer: out-of-fold prediction for every training cycle (outer 5-fold, grouped by engine, seed 0)
   inner: for each outer fold, out-of-fold predictions on its training engines (inner 5-fold), used only to choose tau
usage: python predict.py DATA OUT [models...]"""
import sys, os, json, numpy as np, pandas as pd
from rul_lib import read, fit_predict, folds, oof, SUBSETS

DATA, OUT = sys.argv[1], sys.argv[2]
MODELS = sys.argv[3:] or ['R', 'G', 'Q0.2', 'Q0.1', 'Q0.3']
os.makedirs(f'{OUT}/preds', exist_ok=True)
for model in MODELS:
    for sub in SUBSETS:
        f = f'{OUT}/preds/{model}_{sub}.npz'
        if os.path.exists(f): continue
        d = read(DATA, 'train', sub); t = read(DATA, 'test', sub)
        true = np.loadtxt(f'{DATA}/RUL_{sub}.txt')
        pt = fit_predict(model, d, t); last = t.groupby('unit').cycle.idxmax().values
        test_pred = pt[t.index.get_indexer(last)]
        outer = np.full(len(d), np.nan); inner = {}
        for k, fo in enumerate(folds(d.unit.unique())):
            te = d.unit.isin(fo).values
            outer[te] = fit_predict(model, d[~te], d[te])
            dtr = d[~te].reset_index(drop=True)
            inner[k] = oof(model, dtr)
        np.savez_compressed(f, test_pred=test_pred, test_true=true, outer=outer,
                            **{f'inner{k}': v for k, v in inner.items()})
        print(model, sub, 'test RMSE', round(float(np.sqrt(np.mean((test_pred - true) ** 2))), 2), flush=True)
