"""Evaluation 3: TreeSHAP of model G in the decision-relevant region (true RUL <= 50) and the sensors that dominate
the label-free indicator D at failure (mean z^2 share over the last 10 cycles).  usage: python explain.py DATA RESULTS"""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb, shap
from rul_lib import read, features, SUBSETS, SENS, NAMES, X, LGB, CAP, FEATS
from cmapss_lib import RUNIN
from p3lib import BASE_END

DATA, RES = sys.argv[1], sys.argv[2]
R = {'per_subset': {}}; allabs = []
for sub in SUBSETS:
    d = read(DATA, 'train', sub); F = features(d, d)
    m = lgb.LGBMRegressor(**LGB).fit(F, np.minimum(d.rul.values, CAP))
    idx = np.where(d.rul.values <= 50)[0]; rng = np.random.default_rng(0)
    if len(idx) > 5000: idx = np.sort(rng.choice(idx, 5000, replace=False))
    sv = shap.TreeExplainer(m).shap_values(F.iloc[idx]); a = np.abs(sv); allabs.append(a)
    R['per_subset'][sub] = {f: float(v) for f, v in zip(FEATS, a.mean(0))}
A = np.vstack(allabs).mean(0); tot = A.sum()
feat = dict(zip(FEATS, A / tot))
sensor = {NAMES[int(s[1:])]: float(sum(feat[f'{s}_{k}'] for k in ('v', 'm10', 'm30', 'sl30'))) for s in X}
sensor['cycle'] = float(feat['cycle'])
R['feature_share'] = {k: float(v) for k, v in feat.items()}; R['sensor_share'] = dict(sorted(sensor.items(), key=lambda x: -x[1]))

# indicator D: share of each sensor in mean z^2 over the last 10 cycles (same construction as paper 4)
share = []
for sub in SUBSETS:
    d = read(DATA, 'train', sub)
    early = d[(d.cycle > RUNIN) & (d.cycle <= BASE_END)]
    mu = early.groupby('regime')[X].mean(); sd = early.groupby('regime')[X].std().replace(0, np.nan)
    Z = (d[X] - mu.loc[d.regime].values) / sd.loc[d.regime].values
    for u, g in d.groupby('unit'):
        z = Z.loc[g.index].values; base = z[RUNIN:BASE_END]
        mm, s = np.nanmean(base, 0), np.nanstd(base, 0, ddof=1)
        zz = np.where(np.isfinite(s) & (s > 0), (z - mm) / s, np.nan)
        q = np.nanmean(zz[-10:] ** 2, 0); q = np.nan_to_num(q); share.append(q / q.sum())
share = np.mean(share, 0)
R['indicator_share'] = dict(sorted({NAMES[s]: float(v) for s, v in zip(SENS, share)}.items(), key=lambda x: -x[1]))
top_shap = [k for k in R['sensor_share'] if k != 'cycle'][:5]; top_D = list(R['indicator_share'])[:5]
R['top5'] = dict(shap=top_shap, indicator=top_D, overlap=sorted(set(top_shap) & set(top_D)))
print('SHAP', {k: round(100 * v, 1) for k, v in list(R['sensor_share'].items())[:8]})
print('D', {k: round(100 * v, 1) for k, v in list(R['indicator_share'].items())[:6]})
print('top5', R['top5'])
json.dump(R, open(f'{RES}/shap.json', 'w'), indent=1)
