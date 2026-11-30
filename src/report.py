"""Tables 1 and 4 (accuracy, end-of-life error) and Figures 1-4 of the paper, from the results of predict.py,
decide.py, explain.py and bearings.py.  usage: python report.py DATA RESULTS FIGURES"""
import sys, os, json, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rul_lib import read, folds, trig_rul, SUBSETS, CAP, START
from cmapss_lib import load as load_D
from p3lib import rule

DATA, RES, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(FIG, exist_ok=True)
MODELS = ['R', 'G', 'Q0.3', 'Q0.2', 'Q0.1']
LAB = {'R': 'Ridge', 'G': 'LightGBM', 'Q0.3': 'Q0.3', 'Q0.2': 'Q0.2', 'Q0.1': 'Q0.1'}
PRED = {(m, s): dict(np.load(f'{RES}/preds/{m}_{s}.npz')) for m in MODELS for s in SUBSETS}
SUBD = {s: read(DATA, 'train', s) for s in SUBSETS}
dec = json.load(open(f'{RES}/decisions.json'))
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'R': '#7f7f7f', 'G': '#d55e00', 'Q0.3': '#56b4e9', 'Q0.2': '#0072b2', 'Q0.1': '#003f6b'}

# ---------- Table 1: test RMSE (capped and uncapped) and end-of-life RMSE; Table 4: end-of-life error
T = {}
for m in MODELS:
    row = {}
    for s in SUBSETS:
        p, t = PRED[(m, s)]['test_pred'], PRED[(m, s)]['test_true']
        row[s] = dict(capped=float(np.sqrt(np.mean((p - np.minimum(t, CAP)) ** 2))), uncapped=float(np.sqrt(np.mean((p - t) ** 2))))
    P = np.concatenate([PRED[(m, s)]['test_pred'] for s in SUBSETS]); Tt = np.concatenate([PRED[(m, s)]['test_true'] for s in SUBSETS])
    row['pooled_capped'] = float(np.sqrt(np.mean((P - np.minimum(Tt, CAP)) ** 2)))
    e = []
    for s in SUBSETS:
        d = SUBD[s]; msk = (d.rul.values <= 40) & (d.cycle.values >= START)
        e.append(PRED[(m, s)]['outer'][msk] - d.rul.values[msk])
    e = np.concatenate(e)
    row['eol'] = dict(n=int(len(e)), mean=float(e.mean()), sd=float(e.std(ddof=1)), rmse=float(np.sqrt(np.mean(e ** 2))),
                      p90=float(np.percentile(e, 90)), cost_rate=dec['main']['RUL-' + m]['cost_rate'])
    T[m] = row
n_above = int(sum((PRED[('G', s)]['test_true'] > CAP).sum() for s in SUBSETS))
json.dump(dict(accuracy=T, test_engines_above_cap=n_above), open(f'{RES}/tables.json', 'w'), indent=1)
print('n test engines above cap', n_above)
for m in MODELS:
    r = T[m]; print(m, ' '.join(f"{r[s]['capped']:.1f}[{r[s]['uncapped']:.1f}]" for s in SUBSETS),
                    'EOL mean %+.1f sd %.1f rmse %.1f p90 %+.1f' % (r['eol']['mean'], r['eol']['sd'], r['eol']['rmse'], r['eol']['p90']), 'n', r['eol']['n'])

# ---------- Figure 1: accuracy vs cost
M = dec['main']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for k, (xkey, xl) in enumerate([('pooled_capped', 'Test RMSE, capped true RUL (cycles)'), ('eol', 'Out-of-fold RMSE, true RUL ≤ 40 (cycles)')]):
    a = ax[k]
    for m in MODELS:
        x = T[m][xkey] if xkey == 'pooled_capped' else T[m]['eol']['rmse']
        a.scatter(x, M['RUL-' + m]['cost_rate'], color=COL[m], s=36, zorder=3)
        a.annotate(LAB[m], (x, M['RUL-' + m]['cost_rate']), textcoords='offset points', xytext=(5, 3), fontsize=8)
    for pol, ls in [('ALARM', '--'), ('ALARM-T', ':'), ('ORACLE', '-')]:
        a.axhline(M[pol]['cost_rate'], color='0.5', ls=ls, lw=0.9)
        if k == 1: a.text(a.get_xlim()[1] if False else 0.98, M[pol]['cost_rate'], {'ALARM': 'Alarm', 'ALARM-T': 'Alarm (tuned)', 'ORACLE': 'Perfect information'}[pol],
                          transform=a.get_yaxis_transform(), ha='right', va='bottom', fontsize=7, color='0.35')
    a.set_xlabel(xl); a.set_title('(a)' if k == 0 else '(b)', loc='left', fontsize=9)
ax[0].set_ylabel('Cost rate per 1,000 cycles')
fig.tight_layout(); fig.savefig(f'{FIG}/Figure_1.pdf'); fig.savefig(f'{FIG}/Figure_1.png', dpi=300); plt.close(fig)

# ---------- Figure 2: an engine on which RUL-G failed and RUL-Q0.1 replaced preventively (first such engine by subset and unit)
pe = pd.read_csv(f'{RES}/per_engine_base.csv')
g = pe[pe.policy == 'RUL-G'].set_index(['dataset', 'unit']); q = pe[pe.policy == 'RUL-Q0.1'].set_index(['dataset', 'unit'])
cand = [k for k in g.index if g.loc[k, 'failed'] and not q.loc[k, 'failed']]
fig2 = None
if cand:
    sub, unit = cand[0]; d = SUBD[sub]; ix = np.where(d.unit.values == unit)[0]; cyc = d.cycle.values[ix].astype(float)
    life = cyc.max(); true = life - cyc
    D = {(e['dataset'], e['unit']): e for e in load_D(DATA)}[(sub, unit)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a = ax[0]; a.plot(cyc, np.minimum(true, CAP), color='k', lw=1, label='True RUL (capped)')
    trig = {}
    for m in ('G', 'Q0.1'):
        p = PRED[(m, sub)]['outer'][ix]; tau = float(g.loc[(sub, unit), 'param']) if m == 'G' else float(q.loc[(sub, unit), 'param'])
        a.plot(cyc, p, color=COL[m], lw=1, label=f'{LAB[m]} (τ = {tau:.0f})')
        t = trig_rul(cyc, p, tau); trig[m] = t
        if t is not None: a.axvline(t, color=COL[m], ls='--', lw=0.8)
    a.set_xlim(max(0, life - 120), life + 2); a.set_ylim(-5, 130); a.set_xlabel('Cycle'); a.set_ylabel('RUL (cycles)')
    a.legend(fontsize=7, frameon=False); a.set_title('(a)', loc='left', fontsize=9)
    b = ax[1]; b.plot(D['t'], D['axes'][0], color='0.3', lw=0.9); b.axhline(2.0, color='0.5', ls=':', lw=0.8)
    al = rule(D['axes'][0], 'M4', c=2.0, off=1.1 / 1.2); i = np.where(al)[0]
    if len(i): b.axvline(D['t'][i[0]], color='#009e73', ls='--', lw=0.8)
    b.set_xlabel('Cycle'); b.set_ylabel('Indicator D'); b.set_title('(b)', loc='left', fontsize=9)
    fig.tight_layout(); fig.savefig(f'{FIG}/Figure_2.pdf'); fig.savefig(f'{FIG}/Figure_2.png', dpi=300); plt.close(fig)
    fig2 = dict(dataset=sub, unit=int(unit), life=float(life), trig_G=trig['G'], trig_Q01=trig['Q0.1'],
                tau_G=float(g.loc[(sub, unit), 'param']), tau_Q01=float(q.loc[(sub, unit), 'param']),
                alarm=float(D['t'][i[0]]) if len(i) else None, n_candidates=len(cand))
print('Figure 2 engine', fig2)

# ---------- Figure 3: gap closed by scenario
scen = [('Base', dec['main'])] + [(k, v) for k, v in dec['sensitivity'].items()]
names = {'Base': 'Base\n(L=10, 6)', 'L0': 'L=0', 'L20': 'L=20', 'Cf3': 'Cf/Cp=3', 'Cf10': 'Cf/Cp=10', 'Cf20': 'Cf/Cp=20'}
pols = ['AGE', 'ALARM', 'ALARM-T', 'RUL-R', 'RUL-G', 'RUL-Q0.3', 'RUL-Q0.2', 'RUL-Q0.1']
pc = {'AGE': '#cccccc', 'ALARM': '#009e73', 'ALARM-T': '#8fd1b9', 'RUL-R': COL['R'], 'RUL-G': COL['G'], 'RUL-Q0.3': COL['Q0.3'], 'RUL-Q0.2': COL['Q0.2'], 'RUL-Q0.1': COL['Q0.1']}
fig, a = plt.subplots(figsize=(7.2, 3.0)); w = 0.1
for j, p in enumerate(pols):
    a.bar(np.arange(len(scen)) + (j - 3.5) * w, [100 * s[p]['gap_closed'] for _, s in scen], w, color=pc[p], label=p)
a.set_xticks(range(len(scen))); a.set_xticklabels([names[n] for n, _ in scen]); a.set_ylim(50, 101); a.set_ylabel('Cost gap closed (%)')
a.legend(ncol=8, fontsize=6.5, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
fig.tight_layout(); fig.savefig(f'{FIG}/Figure_3.pdf'); fig.savefig(f'{FIG}/Figure_3.png', dpi=300); plt.close(fig)

# ---------- Figure 4: SHAP vs indicator shares
sh = json.load(open(f'{RES}/shap.json')); ss, ind = sh['sensor_share'], sh['indicator_share']
keys = sorted(set(ss) | set(ind), key=lambda k: -(ss.get(k, 0)))
fig, a = plt.subplots(figsize=(7.2, 3.0)); x = np.arange(len(keys))
a.bar(x - 0.2, [100 * ss.get(k, 0) for k in keys], 0.4, color='#0072b2', label='LightGBM mean |SHAP|, true RUL ≤ 50')
a.bar(x + 0.2, [100 * ind.get(k, 0) for k in keys], 0.4, color='#bbbbbb', label='Indicator D, last 10 cycles')
a.set_xticks(x); a.set_xticklabels(['Cycle' if k == 'cycle' else k for k in keys], rotation=45, ha='right'); a.set_ylabel('Share (%)')
a.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f'{FIG}/Figure_4.pdf'); fig.savefig(f'{FIG}/Figure_4.png', dpi=300); plt.close(fig)
json.dump(dict(figure2=fig2), open(f'{RES}/figures.json', 'w'), indent=1, default=float)
print('figures written')
