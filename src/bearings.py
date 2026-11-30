"""Secondary: transfer check on 33 failed bearings (IMS, XJTU-SY, FEMTO; pooled series of paper 2), leave-one-bearing-out.
usage: python bearings.py POOLED_CSV RESULTS"""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from p3lib import rule, persist, BASE_END, RUNIN, MIN_SNAP
from rul_lib import LGB, _roll

POOLED, RES = sys.argv[1], sys.argv[2]
Cp, Cf, LEAD, K = 1.0, 6.0, 0.01, 3
TAUS = [round(0.01 * i, 2) for i in range(1, 31)]


def load():
    u = pd.read_csv(POOLED, low_memory=False); B = []
    for (ds, unit), g in u.groupby(['dataset', 'unit'], sort=False):
        if g.n_snap.iloc[0] < MIN_SNAP: continue
        axes = [s.sort_values('idx') for _, s in g.groupby('axis', sort=False)]
        n = min(len(s) for s in axes); feats = []; ratios = []
        for s in axes:
            cols = []
            for v in ('rms', 'kurtosis'):
                x = s[v].values[:n]; r = x / x[RUNIN:BASE_END].mean()
                if v == 'rms': ratios.append(r)
                z = r[:, None]; m = np.minimum(np.arange(1, n + 1), 30)[:, None].astype(float); i = np.arange(n, dtype=float)[:, None]
                Sy = _roll(z, 30); Sjy = _roll(z * i, 30); a = i - m + 1; Sxx = m * (m ** 2 - 1) / 12.0
                sl = np.where(m > 1, (Sjy - (a + i) / 2 * Sy) / np.where(Sxx > 0, Sxx, 1), 0.0)
                cols += [r, (_roll(z, 10) / np.minimum(np.arange(1, n + 1), 10)[:, None])[:, 0], (Sy / m)[:, 0], sl[:, 0]]
            feats.append(np.column_stack(cols))
        F = np.max(np.stack(feats), 0)          # worst axis of each feature
        s0 = axes[0]
        B.append(dict(dataset=ds, unit=unit, F=F, y=s0.ttg_frac.values[:n], t=s0.t_h.values[:n], life=float(s0.life_h.iloc[0]), ratios=ratios))
    return B


def fit(Bs, model):
    X = np.vstack([b['F'] for b in Bs]); y = np.concatenate([b['y'] for b in Bs])
    kw = dict(objective='quantile', alpha=0.2) if model == 'Q' else {}
    return lgb.LGBMRegressor(**LGB, **kw).fit(X, y)


def trig(b, p, tau):
    c = persist(p <= tau, K); c[:BASE_END] = False; i = np.where(c)[0]
    return float(b['t'][i[0]]) if len(i) else None


def outcome(b, ts):
    L = LEAD * b['life']
    if ts is None or b['life'] <= ts + L: return Cf, 1.0, True
    return Cp, (ts + L) / b['life'], False


def rate(o): return sum(x[0] for x in o) / sum(x[1] for x in o)


B = load(); n = len(B); print('bearings', n, flush=True)
R = {}
alarm = []
for b in B:
    a = np.logical_or.reduce([rule(r, 'M4', c=1.2, off=1.1 / 1.2) for r in b['ratios']]); i = np.where(a)[0]
    alarm.append(outcome(b, float(b['t'][i[0]]) if len(i) else None))
oracle = []
for b in B:
    ok = np.where(b['t'] + LEAD * b['life'] < b['life'])[0]; oracle.append(outcome(b, float(b['t'][ok[-1]])))
rtf = [(Cf, 1.0, True)] * n
pol = {'RTF': rtf, 'ALARM': alarm, 'ORACLE': oracle}
for model in ('G', 'Q'):
    outs = []; taus = []
    for j in range(n):
        tr = [B[i] for i in range(n) if i != j]
        inner = [None] * len(tr)   # inner 5-fold out-of-fold predictions on the 32 training bearings (amendment A1)
        for f in range(5):
            te_i = [i for i in range(len(tr)) if i % 5 == f]
            m = fit([tr[k] for k in range(len(tr)) if k % 5 != f], model)
            for i in te_i: inner[i] = m.predict(tr[i]['F'])
        tau = min(TAUS, key=lambda t: rate([outcome(tr[i], trig(tr[i], inner[i], t)) for i in range(len(tr))]))
        m = fit(tr, model); p = m.predict(B[j]['F']); outs.append(outcome(B[j], trig(B[j], p, tau))); taus.append(tau)
        print(model, j, B[j]['unit'], tau, outs[-1], flush=True)
    pol['RUL-' + model] = outs; R['tau_' + model] = taus
r = {p: rate(o) for p, o in pol.items()}
R['policies'] = {p: dict(cost_rate=r[p], failures=int(sum(x[2] for x in o)), gap_closed=(r['RTF'] - r[p]) / (r['RTF'] - r['ORACLE']),
                         mean_used_life=float(np.mean([x[1] for x in o if not x[2]])) if any(not x[2] for x in o) else None)
                 for p, o in pol.items()}
R['per_bearing'] = [dict(dataset=b['dataset'], unit=b['unit'], **{p: list(pol[p][i]) for p in pol}) for i, b in enumerate(B)]
print({p: (round(v['cost_rate'], 3), v['failures'], round(100 * v['gap_closed'], 1)) for p, v in R['policies'].items()})
json.dump(R, open(f'{RES}/bearings.json', 'w'), indent=1, default=float)
