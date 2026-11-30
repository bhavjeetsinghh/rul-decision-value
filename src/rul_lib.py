"""Paper 5 library: C-MAPSS features, RUL models, maintenance policies and cost (see ../PROTOCOL.md)."""
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

SENS = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]
NAMES = {2: 'T24', 3: 'T30', 4: 'T50', 7: 'P30', 8: 'Nf', 9: 'Nc', 11: 'Ps30', 12: 'phi', 13: 'NRf', 14: 'NRc',
         15: 'BPR', 17: 'htBleed', 20: 'W31', 21: 'W32'}
SUBSETS = ['FD001', 'FD002', 'FD003', 'FD004']
X = [f'x{i}' for i in SENS]
CAP, START, K = 125, 61, 3
LGB = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, random_state=0, verbose=-1, n_jobs=2)
FEATS = [f'{s}_{k}' for s in X for k in ('v', 'm10', 'm30', 'sl30')] + ['cycle']


def read(DATA, kind, sub):
    cols = ['unit', 'cycle', 's1', 's2', 's3'] + [f'x{i}' for i in range(1, 22)]
    d = pd.read_csv(f'{DATA}/{kind}_{sub}.txt', sep=r'\s+', header=None, names=cols)
    d['regime'] = d.s1.round().astype(int) if sub in ('FD002', 'FD004') else 0
    if kind == 'train':
        d['rul'] = d.groupby('unit').cycle.transform('max') - d.cycle
    return d


def _roll(v, w):
    """rolling sum over the last w rows (fewer at the start) of a 2-D array"""
    c = np.cumsum(np.vstack([np.zeros((1, v.shape[1])), v]), 0); n = len(v); i = np.arange(1, n + 1)
    return c[i] - c[np.maximum(i - w, 0)]


def features(d, fit):
    """Regime-normalise with statistics of `fit` (training engines of this fit), then causal per-engine features:
    value, mean of last 10 and 30 cycles, least-squares slope over last 30 cycles (0 with one cycle), cycle number."""
    mu = fit.groupby('regime')[X].mean(); sd = fit.groupby('regime')[X].std().replace(0, 1.0).fillna(1.0)
    Z = np.nan_to_num((d[X].values - mu.reindex(d.regime).values) / sd.reindex(d.regime).values)
    out = np.zeros((len(d), len(FEATS)))
    for u, ix in d.groupby('unit', sort=False).indices.items():
        z = Z[ix]; n = len(z); i = np.arange(n, dtype=float)[:, None]
        m10 = _roll(z, 10) / np.minimum(np.arange(1, n + 1), 10)[:, None]
        m = np.minimum(np.arange(1, n + 1), 30)[:, None].astype(float)
        Sy = _roll(z, 30); Sjy = _roll(z * i, 30); a = i - m + 1
        Sxx = m * (m ** 2 - 1) / 12.0
        sl = np.where(m > 1, (Sjy - (a + i) / 2 * Sy) / np.where(Sxx > 0, Sxx, 1), 0.0)
        blk = np.stack([z, m10, Sy / m, sl], 2).reshape(n, -1)
        out[ix, :-1] = blk; out[ix, -1] = d.cycle.values[ix]
    return pd.DataFrame(out, columns=FEATS, index=d.index)


def fit_predict(model, dtr, dte):
    """Train `model` ('R', 'G', 'Q0.2', ...) on dtr, predict every row of dte. Features use dtr statistics only."""
    Ftr, Fte = features(dtr, dtr), features(dte, dtr)
    y = np.minimum(dtr.rul.values, CAP)
    if model == 'R':
        sc = StandardScaler().fit(Ftr); m = Ridge(alpha=1.0).fit(sc.transform(Ftr), y); return m.predict(sc.transform(Fte))
    if model == 'G':
        m = lgb.LGBMRegressor(**LGB).fit(Ftr, y); return m.predict(Fte)
    if model.startswith('Q'):
        m = lgb.LGBMRegressor(objective='quantile', alpha=float(model[1:]), **LGB).fit(Ftr, y); return m.predict(Fte)
    raise ValueError(model)


def folds(units, k=5, seed=0):
    u = np.array(sorted(units)); rng = np.random.default_rng(seed); rng.shuffle(u)
    return [set(u[i::k]) for i in range(k)]


def oof(model, d, k=5, seed=0):
    """Out-of-fold predictions for every row of d (engine-grouped k-fold)."""
    p = np.full(len(d), np.nan)
    for f in folds(d.unit.unique(), k, seed):
        te = d.unit.isin(f).values
        p[te] = fit_predict(model, d[~te], d[te])
    return p


# ---------------- policies: engine -> trigger cycle (or None)
def trig_rul(cyc, pred, tau):
    b = (pred <= tau) & (cyc >= START)
    c = np.convolve(b.astype(int), np.ones(K, int))[:len(b)] >= K
    i = np.where(c)[0]
    return float(cyc[i[0]]) if len(i) else None


def outcome(life, tstar, L, Cp=1.0, Cf=6.0):
    if tstar is None or life <= tstar + L: return Cf, life, True
    return Cp, tstar + L, False


def rate(outs):
    c = sum(o[0] for o in outs); n = sum(o[1] for o in outs)
    return 1000.0 * c / n


def eng_table(d, pred):
    """list of (unit, cycles, predictions, life)"""
    out = []
    for u, g in d.groupby('unit', sort=False):
        idx = g.index if pred is None else None
        out.append((u, g.cycle.values.astype(float), None if pred is None else pred[d.index.get_indexer(g.index)], float(g.cycle.max())))
    return out


def best_tau(engs, L, Cp=1.0, Cf=6.0, grid=range(1, 81)):
    best = None
    for tau in grid:
        r = rate([outcome(life, trig_rul(c, p, tau), L, Cp, Cf) for _, c, p, life in engs])
        if best is None or r < best[1] - 1e-12: best = (tau, r)
    return best[0]


def best_age(lives, L, Cp=1.0, Cf=6.0, grid=range(61, 401)):
    best = None
    for T in grid:
        r = rate([outcome(l, float(T), L, Cp, Cf) for l in lives])
        if best is None or r < best[1] - 1e-12: best = (T, r)
    return best[0]
