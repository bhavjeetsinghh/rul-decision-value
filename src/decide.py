"""Evaluation 2: maintenance decisions on the 709 training trajectories (nested CV), main setting and sensitivity.
usage: python decide.py DATA RESULTS"""
import sys, json, numpy as np, pandas as pd
from rul_lib import read, folds, trig_rul, outcome, rate, best_tau, best_age, SUBSETS, CAP
from cmapss_lib import load as load_D
from p3lib import rule

DATA, RES = sys.argv[1], sys.argv[2]
MODELS = ['R', 'G', 'Q0.2', 'Q0.1', 'Q0.3']
CG = [1.25 + 0.25 * i for i in range(12)]

D = {(e['dataset'], e['unit']): e for e in load_D(DATA)}


def alarm_trig(e, c):
    a = rule(e['axes'][0], 'M4', c=c, off=1.1 / 1.2)
    i = np.where(a)[0]
    return float(e['t'][i[0]]) if len(i) else None


ALARM_CACHE = {c: {k: alarm_trig(e, c) for k, e in D.items()} for c in [2.0] + CG}
SUBD = {sub: read(DATA, 'train', sub) for sub in SUBSETS}
PRED = {(m, sub): dict(np.load(f'{RES}/preds/{m}_{sub}.npz')) for m in MODELS for sub in SUBSETS}


def engines(d, p):
    return [(u, d.cycle.values[ix].astype(float), p[ix], float(d.cycle.values[ix].max()))
            for u, ix in d.groupby('unit', sort=False).indices.items()]


def run(L=10, Cp=1.0, Cf=6.0):
    rows = []
    for sub in SUBSETS:
        d = SUBD[sub]
        for k, fo in enumerate(folds(d.unit.unique())):
            te = d.unit.isin(fo).values
            dtr = d[~te].reset_index(drop=True); dte = d[te].reset_index(drop=True)
            tr_units = dtr.unit.unique(); te_units = dte.unit.unique()
            lives_tr = dtr.groupby('unit').cycle.max().values.astype(float)
            choice = {}
            choice['AGE'] = best_age(lives_tr, L, Cp, Cf)
            choice['ALARM-T'] = min(CG, key=lambda c: rate([outcome(D[(sub, u)]['life'], ALARM_CACHE[c][(sub, u)], L, Cp, Cf) for u in tr_units]))
            for m in MODELS:
                choice['RUL-' + m] = best_tau(engines(dtr, PRED[(m, sub)][f'inner{k}']), L, Cp, Cf)
            te_eng = {m: {u: (c, p) for u, c, p, _ in engines(dte, PRED[(m, sub)]['outer'][te])} for m in MODELS}
            for u in te_units:
                life = D[(sub, u)]['life']
                trig = {'RTF': None, 'AGE': None, 'ALARM': ALARM_CACHE[2.0][(sub, u)],
                        'ALARM-T': ALARM_CACHE[choice['ALARM-T']][(sub, u)], 'ORACLE': life - L - 1}
                for m in MODELS:
                    c, p = te_eng[m][u]; trig['RUL-' + m] = trig_rul(c, p, choice['RUL-' + m])
                for pol, t in trig.items():
                    if pol == 'AGE':     # age replacement is planned in advance: replacement at age T
                        T = float(choice['AGE']); o = outcome(life, T - L, L, Cp, Cf)
                    else:
                        o = outcome(life, t, L, Cp, Cf)
                    rows.append(dict(dataset=sub, unit=int(u), fold=k, policy=pol, life=life, cost=o[0], length=o[1], failed=o[2],
                                     param=choice.get(pol)))
    return pd.DataFrame(rows)


def summary(df):
    out = {}
    piv = {p: g.set_index(['dataset', 'unit']).sort_index() for p, g in df.groupby('policy')}
    r = {p: rate(list(zip(g.cost, g.length))) for p, g in piv.items()}
    for p, g in piv.items():
        prev = g[~g.failed]
        out[p] = dict(cost_rate=r[p], failures=int(g.failed.sum()), n=len(g),
                      wasted_mean=float((prev.life - prev.length).mean()) if len(prev) else None,
                      gap_closed=float((r['RTF'] - r[p]) / (r['RTF'] - r['ORACLE'])),
                      by_subset={s: dict(cost_rate=rate(list(zip(h.cost, h.length))), failures=int(h.failed.sum()))
                                 for s, h in g.groupby(level=0)},
                      params=sorted(map(str, g.param.dropna().unique().tolist())) if g.param.notna().any() else None)
    return out, piv


def boot(piv, pairs, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = piv['RTF'].index; strata = [np.where(keys.get_level_values(0) == s)[0] for s in SUBSETS]
    C = {p: piv[p].cost.values for p in piv}; Lg = {p: piv[p].length.values for p in piv}
    res = {a + ' - ' + b: [] for a, b in pairs}
    for _ in range(B):
        ix = np.concatenate([rng.choice(s, len(s)) for s in strata])
        for a, b in pairs:
            res[a + ' - ' + b].append(1000 * (C[a][ix].sum() / Lg[a][ix].sum() - C[b][ix].sum() / Lg[b][ix].sum()))
    out = {}
    for (a, b) in pairs:
        v = np.array(res[a + ' - ' + b]); est = 1000 * (C[a].sum() / Lg[a].sum() - C[b].sum() / Lg[b].sum())
        out[a + ' - ' + b] = dict(diff=float(est), ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
    return out


PAIRS = [('RUL-Q0.2', 'RUL-G'), ('RUL-Q0.1', 'RUL-G'), ('RUL-Q0.3', 'RUL-G'), ('RUL-G', 'RUL-R'),
         ('RUL-G', 'ALARM'), ('RUL-Q0.2', 'ALARM'), ('RUL-G', 'ALARM-T'), ('RUL-Q0.2', 'ALARM-T'),
         ('RUL-G', 'AGE'), ('RUL-Q0.2', 'AGE'), ('ALARM', 'AGE'), ('RUL-Q0.1', 'ALARM')]

R = {}
# accuracy
acc = {}
for m in MODELS:
    tp = np.concatenate([PRED[(m, s)]['test_pred'] for s in SUBSETS]); tt = np.concatenate([PRED[(m, s)]['test_true'] for s in SUBSETS])
    def sc(p, t):
        e = p - t; return float(np.sum(np.where(e < 0, np.exp(-e / 13) - 1, np.exp(e / 10) - 1)))
    acc[m] = dict(test_rmse={s: float(np.sqrt(np.mean((PRED[(m, s)]['test_pred'] - PRED[(m, s)]['test_true']) ** 2))) for s in SUBSETS},
                  test_score={s: sc(PRED[(m, s)]['test_pred'], PRED[(m, s)]['test_true']) for s in SUBSETS},
                  test_rmse_pooled=float(np.sqrt(np.mean((tp - tt) ** 2))), test_score_pooled=sc(tp, tt))
    o = []; t = []
    for s in SUBSETS:
        y = SUBD[s].rul.values; msk = y <= CAP; o.append(PRED[(m, s)]['outer'][msk]); t.append(y[msk])
    o = np.concatenate(o); t = np.concatenate(t)
    acc[m]['oof_rmse_le125'] = float(np.sqrt(np.mean((o - t) ** 2))); acc[m]['oof_score_le125'] = sc(o, t)
R['accuracy'] = acc
print('ACCURACY', {m: (round(a['test_rmse_pooled'], 2), {s: round(v, 2) for s, v in a['test_rmse'].items()}, round(a['oof_rmse_le125'], 2)) for m, a in acc.items()}, flush=True)

df = run(); df.to_csv(f'{RES}/per_engine_base.csv', index=False)
S, piv = summary(df); R['main'] = S; R['bootstrap'] = boot(piv, PAIRS)
print('MAIN', {p: (round(v['cost_rate'], 2), v['failures'], round(v['gap_closed'], 3), v['wasted_mean'] and round(v['wasted_mean'], 1)) for p, v in S.items()}, flush=True)
print('BOOT', {k: (round(v['diff'], 2), [round(x, 2) for x in v['ci']]) for k, v in R['bootstrap'].items()}, flush=True)
sens = {}
for lab, kw in [('L0', dict(L=0)), ('L20', dict(L=20)), ('Cf3', dict(Cf=3.0)), ('Cf10', dict(Cf=10.0)), ('Cf20', dict(Cf=20.0))]:
    s, _ = summary(run(**kw)); sens[lab] = s
    print(lab, {p: (round(v['cost_rate'], 2), v['failures']) for p, v in s.items()}, flush=True)
R['sensitivity'] = sens
json.dump(R, open(f'{RES}/decisions.json', 'w'), indent=1, default=float)
