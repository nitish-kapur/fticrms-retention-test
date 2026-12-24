# This program is a part of a larger Biofuel production project.
# X = LDPE

from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import hypergeom

BASE = Path(__file__).resolve().parent
SRC = BASE / '_.xlsx'
SEED = 20261222
NSIM = 10000
BIO = ['CS', 'WS', 'RS (PR 121)', 'RS (PR 126) Bottom', 'RS (PR 126) Top', 'RS (PR 126) Middle']
S = {'LDPE-RS(PR 126)': 'LDPE-RS(PR 126)',
     'Filtered blend': 'CS-LDPE-RS(PR 126)-WS-(Filtered)',
     'Unfiltered blend': 'CS-LDPE-RS(PR 126)-WS',
     'CS-LDPE-SB-WS': 'CS-LDPE-SB-WS'}

allm = {m: pd.read_excel(SRC, sheet_name=m) for m in ['ESI(+)', 'ESI(-)', 'APPI(+)']}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

def draw_weighted(rng, w, nB):
    k = rng.random(len(w)) ** (1.0 / w)
    return np.argpartition(-k, nB - 1)[:nB]

rows, extra, meta = [], [], []
for mode, df in allm.items():
    cols = ['LDPE'] + BIO + list(S.values())
    g = df.groupby('Neutral formula')
    pres = g[cols].agg(lambda x: x.notna().any())
    cls = g['Class (neutral)'].first(); nc = g['#C'].first()
    U = pres.index.values; N = len(U)
    stratum = (cls.loc[U].astype(str) + '|' + (nc.loc[U] // 5).astype(int).astype(str)).values
    codes, uniq = pd.factorize(stratum)
    A = pres['LDPE'].values; nA = int(A.sum())
    bio = pres[BIO].any(axis=1).values; nbio = int(bio.sum())
    w = pres[BIO].sum(axis=1).values.astype(float) + 1.0
    meta.append(dict(mode=mode, universe=N, ldpe=nA, biomass=nbio, strata=len(uniq)))
    rng = np.random.default_rng(SEED); sims = {}
    for name, col in S.items():
        B = pres[col].values; nB = int(B.sum())
        k = int((A & B).sum())
        kb = int((bio & B).sum())
        r1 = np.empty(NSIM); r2 = np.empty(NSIM); r3 = np.empty(NSIM)
        for i in range(NSIM):
            r1[i] = A[rng.choice(N, nB, replace=False)].sum()
        bys = [(np.where(codes == c)[0], int(B[codes == c].sum())) for c in range(len(uniq))]
        bys = [(ix, m) for ix, m in bys if m > 0]
        for i in range(NSIM):
            r2[i] = sum(A[rng.choice(ix, m, replace=False)].sum() for ix, m in bys)
        for i in range(NSIM):
            r3[i] = A[draw_weighted(rng, w, nB)].sum()
        sims[name] = (r1, r2, r3, k, nB)
        lo, hi = wilson(k, nA)

        def sm(r, pre):
            return {pre + 'mean': 100 * r.mean() / nA,
                    pre + 'lo': 100 * np.percentile(r, 2.5) / nA,
                    pre + 'hi': 100 * np.percentile(r, 97.5) / nA,
                    pre + 'p': (1 + (r >= k).sum()) / (NSIM + 1),
                    pre + 'plow': (1 + (r <= k).sum()) / (NSIM + 1),
                    pre + 'fold': k / r.mean()}
        d = dict(mode=mode, comparison=name, n_blend=nB, n_ldpe=nA, k=k, obs=100 * k / nA,
                 ci_lo=lo, ci_hi=hi, p_hyp=hypergeom.sf(k - 1, N, nA, nB),
                 bio_ret=100 * kb / nbio, n_bio=nbio)
        d.update(sm(r1, 'u_')); d.update(sm(r2, 's_')); d.update(sm(r3, 'w_'))
        rows.append(d)

    f = sims['Filtered blend']; u = sims['Unfiltered blend']
    e = dict(mode=mode, obs_diff=100 * (f[3] / nA - u[3] / nA))
    for j, pre in enumerate(['u_', 's_', 'w_']):
        dd = 100 * (f[j] - u[j]) / nA
        e.update({pre + 'mean': dd.mean(), pre + 'lo': np.percentile(dd, 2.5), pre + 'hi': np.percentile(dd, 97.5),
                  pre + 'p': (1 + (np.abs(dd - dd.mean()) >= abs(e['obs_diff'] - dd.mean())).sum()) / (NSIM + 1)})
    extra.append(e)

R = pd.DataFrame(rows)

m = R[R.comparison != 'CS-LDPE-SB-WS']
for pre in ['s_', 'w_']:
    order = m[pre + 'p'].sort_values().index; K = len(m); adj = {}; prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1, (K - r) * m[pre + 'p'][i])); adj[i] = prev
    R[pre + 'holm'] = pd.Series(adj)

for pre in ['s_', 'w_']:
    order = m[pre + 'plow'].sort_values().index; K = len(m); adj = {}; prev = 0
    for r, i in enumerate(order):
        prev = max(prev, min(1, (K - r) * m[pre + 'plow'][i])); adj[i] = prev
    R[pre + 'holm_low'] = pd.Series(adj)

with pd.ExcelWriter(BASE / 'retention_results_all_formulae.xlsx') as xw:
    R.to_excel(xw, sheet_name='Retention', index=False)
    pd.DataFrame(extra).to_excel(xw, sheet_name='Difference', index=False)
    pd.DataFrame(meta).to_excel(xw, sheet_name='List sizes', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
b1 = ['mode', 'comparison', 'obs', 'bio_ret', 'u_mean', 'u_lo', 'u_hi', 'u_p', 's_mean', 's_lo', 's_hi', 's_p']
b2 = ['mode', 'comparison', 'w_mean', 'w_lo', 'w_hi', 'w_p', 's_holm', 'w_holm', 's_plow', 'u_plow', 'w_plow', 's_holm_low', 'w_holm_low']
b3 = ['mode', 'comparison', 'obs', 'ci_lo', 'ci_hi', 'p_hyp']
print(R[b1].round(4).to_string(na_rep='-'))
print(R[b2].round(4).to_string(na_rep='-'))
print(R[b3].to_string(na_rep='-', float_format=lambda x: f'{x:.4g}'))
print(pd.DataFrame(extra).round(2).to_string())
print(pd.DataFrame(meta))
