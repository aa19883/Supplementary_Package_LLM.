"""Additional analyses requested in review round 3. Deterministic; seed 20261122.
usage: python3 analysis_extra.py data/philter_cells.csv results/results_extra.json"""
import json, math, csv, sys, itertools
import numpy as np
from scipy import stats
rng = np.random.default_rng(20261122)
SRC, OUTJ = sys.argv[1], sys.argv[2]
METR = ['F1', 'F2', 'F3', 'F4', 'S1', 'S2', 'S3']
LOAD = {'Low': 0, 'Medium': 1, 'High': 2}
cells = list(csv.DictReader(open(SRC)))
papers = []
for c in cells:
    if c['paper_label'] not in papers: papers.append(c['paper_label'])
N = len(papers); pidx = {p: i for i, p in enumerate(papers)}
final = np.zeros((N, 7), int); draft = np.zeros((N, 7), int); A = np.zeros((N, 7), int); B = np.zeros((N, 7), int)
strat = np.empty(N, dtype=object); year = np.zeros(N, int); cites = np.zeros(N, int)
for c in cells:
    i, j = pidx[c['paper_label']], METR.index(c['metric'])
    final[i, j] = LOAD[c['final']]; draft[i, j] = LOAD[c['draft_arbitrated']]
    A[i, j] = LOAD[c['model_a_o4mini']]; B[i, j] = LOAD[c['model_b_gemini']]
    strat[i] = c['strategy']; year[i] = int(c['year']); cites[i] = int(c['citation_count'])
strat = np.array(list(strat)); dis = (final != draft)
GR = ['Feature', 'Similarity', 'Identity', 'Hybrid']; gi = np.array([GR.index(s) for s in strat])
res = {}
def pct(x): return [float(v) for v in np.percentile(x, [2.5, 97.5])]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return [(c - h) / d, (c + h) / d]

# ============ 1. kappa: pooled vs metric-conditioned ============
W = np.array([[abs(a - b) / 2 for b in range(3)] for a in range(3)])
def mats(f, d, idx=None):
    if idx is None: idx = np.arange(f.shape[0])
    out = []
    for j in range(7):
        M = np.zeros((3, 3)); np.add.at(M, (f[idx, j], d[idx, j]), 1); out.append(M)
    return np.array(out)
def kap_set(Ms):
    n_j = Ms.sum((1, 2)); n = n_j.sum()
    P = Ms / n_j[:, None, None]; r = P.sum(2); c = P.sum(1)
    po_j = np.trace(P, axis1=1, axis2=2); pe_j = (r * c).sum(1)
    Dobs_j = (P * W).sum((1, 2)); Dexp_j = np.einsum('ji,jk,ik->j', r, c, W)
    out = {}
    # (a) pooled over metrics (marginals pooled across rubric questions)
    Mp = Ms.sum(0) / n; rp, cp = Mp.sum(1), Mp.sum(0)
    out['pooled_unw'] = (np.trace(Mp) - (rp * cp).sum()) / (1 - (rp * cp).sum())
    out['pooled_w'] = 1 - (Mp * W).sum() / (np.outer(rp, cp) * W).sum()
    # (b) metric-conditioned chance, weighted by number of ratings
    po = (n_j * po_j).sum() / n; pe = (n_j * pe_j).sum() / n
    out['cond_unw'] = (po - pe) / (1 - pe)
    out['cond_w'] = 1 - (n_j * Dobs_j).sum() / (n_j * Dexp_j).sum()
    # (c) unweighted mean of metric-specific kappas
    out['mean_metric_unw'] = float(np.mean((po_j - pe_j) / (1 - pe_j)))
    out['mean_metric_w'] = float(np.mean(1 - Dobs_j / Dexp_j))
    return out
obs = kap_set(mats(final, draft)); bs = {k: [] for k in obs}
for _ in range(5000):
    idx = rng.integers(0, N, N); r_ = kap_set(mats(final, draft, idx))
    for k in obs: bs[k].append(r_[k])
res['kappa_targets'] = {k: dict(est=float(obs[k]), ci=pct(np.array(bs[k])[~np.isnan(bs[k])])) for k in obs}
Ms = mats(final, draft)
res['chance_terms'] = dict(pooled_pe=float((lambda Mp: (Mp.sum(1) * Mp.sum(0)).sum())(Ms.sum(0) / Ms.sum())),
                           cond_pe=float((Ms.sum((1, 2)) * ((Ms / Ms.sum((1, 2))[:, None, None]).sum(2) * (Ms / Ms.sum((1, 2))[:, None, None]).sum(1)).sum(1)).sum() / Ms.sum()),
                           po=float(np.trace(Ms.sum(0)) / Ms.sum()))
# ============ 2. inter-model disagreement and arbitrator alignment ============
inter = (A != B)
armA = (draft == A) & inter; armB = (draft == B) & inter; neither = inter & ~armA & ~armB
agree_cells_ok = bool(((draft == A) | ~(A == B)).all())     # when the two drafters agree, the draft equals them
res['inter'] = dict(k=int(inter.sum()), n=int(inter.size), rate=float(inter.mean()), arb_equals_A=int(armA.sum()), arb_equals_B=int(armB.sum()),
                    arb_neither=int(neither.sum()), arb_equals_both_when_agree=agree_cells_ok,
                    A_vs_final=int((A == final).sum()), B_vs_final=int((B == final).sum()), arb_vs_final=int((draft == final).sum()),
                    by_metric={m: int(inter[:, j].sum()) for j, m in enumerate(METR)},
                    papers_with=int((inter.sum(1) > 0).sum()), per_paper={int(c): int((inter.sum(1) == c).sum()) for c in sorted(set(inter.sum(1)))})
y = (~inter).astype(float)
def rho_hat(yy):
    n = yy.shape[0]; M = 7; pb = yy.mean()
    msb = M * np.sum((yy.mean(1) - pb) ** 2) / (n - 1); msw = np.sum(yy.sum(1) - yy.sum(1) ** 2 / M) / (n * (M - 1)); return (msb - msw) / (msb + (M - 1) * msw)
rho = rho_hat(y)
res['inter']['rho'] = float(rho); res['inter']['deff'] = float(1 + 6 * max(rho, 0))
nb = inter.sum(1); ab = armA.sum(1); bb = armB.sum(1); nn = neither.sum(1)
rate_b, shareB, shareA = [], [], []
for _ in range(10000):
    idx = rng.integers(0, N, N)
    rate_b.append(nb[idx].sum() / (7 * N)); den = nb[idx].sum()
    shareB.append(bb[idx].sum() / den); shareA.append(ab[idx].sum() / den)
res['inter']['boot_rate_ci'] = pct(rate_b); res['inter']['wilson'] = wilson(int(inter.sum()), 385)
res['inter']['boot_shareB_ci'] = pct(shareB); res['inter']['boot_shareA_ci'] = pct(shareA)
res['inter']['binom_p'] = float(stats.binomtest(int(armB.sum()), int(armA.sum() + armB.sum()), 0.5).pvalue)
res['inter']['wilson_shareB'] = wilson(int(armB.sum()), int(inter.sum()))
net = (bb - ab); nz = net[net != 0]; obsS = abs(nz.sum()); BB = 200000
flips = rng.choice([-1, 1], size=(BB, len(nz))); ex = int((np.abs(flips @ nz) >= obsS).sum())
res['inter']['signflip'] = dict(stat=int(nz.sum()), papers_nonzero=int(len(nz)), B=BB, exceed=ex, p=(ex + 1) / (BB + 1))
res['inter']['shareB_by_paper'] = dict(papers_B_more=int((net > 0).sum()), papers_A_more=int((net < 0).sum()), tied=int(((net == 0) & (nb > 0)).sum()))
# ============ 3. Cochran Q sensitivity: paper-resampled centred joint test ============
Y = (~dis).astype(float)
def contr(Yb): p_ = Yb.mean(0); return p_ - p_.mean()
d0 = contr(Y); Bq = 20000
bd = np.array([contr(Y[rng.integers(0, N, N)]) for _ in range(Bq)])
S = np.cov(bd.T); Sp = np.linalg.pinv(S, rcond=1e-10, hermitian=True)
W0 = float(d0 @ Sp @ d0); Wb = np.einsum('bi,ij,bj->b', bd - d0, Sp, bd - d0)
exq = int((Wb >= W0 - 1e-12).sum())
res['q_sensitivity'] = dict(W=W0, df=int(np.linalg.matrix_rank(S, tol=1e-10)), B=Bq, exceed=exq, p_boot=(exq + 1) / (Bq + 1), p_wald_chi2=float(stats.chi2.sf(W0, 6)),
                            rank=int(np.linalg.matrix_rank(S, tol=1e-10)),
                            metric_marg={m: float(Y[:, j].mean()) for j, m in enumerate(METR)})
# Cochran Q (reference) and a within-paper permutation preserving each paper's total only: already in main results
# between-metric correlation of agreement indicators (heterogeneous dependence)
cor = np.corrcoef(Y.T); off = cor[np.triu_indices(7, 1)]
res['q_sensitivity']['pairwise_phi_range'] = [float(np.nanmin(off)), float(np.nanmax(off))]
# ============ 4. exact strategy x label tables ============
lf = lambda n: math.lgamma(n + 1)
def exact_p(T):
    T = np.array(T, int); rs = T.sum(1); cs = T.sum(0); n = T.sum(); nr, nc = T.shape
    def stat(t):
        E = np.outer(t.sum(1), t.sum(0)) / n; return float(((t - E) ** 2 / np.where(E > 0, E, 1)).sum())
    s0 = stat(T); lc = sum(lf(c) for c in cs) + sum(lf(r) for r in rs) - lf(n)
    tot = 0.0; ntab = 0; exceed = 0
    def comps(total, caps):
        # all vectors v of length len(caps)-1 plus remainder, nonneg, bounded by caps, sum = total
        k = len(caps)
        def rec(i, left, acc):
            if i == k - 1:
                if left <= caps[i]: yield acc + [left]
                return
            for v in range(min(left, caps[i]) + 1):
                yield from rec(i + 1, left - v, acc + [v])
        yield from rec(0, total, [])
    def rec_rows(r, caps, rows):
        nonlocal tot, ntab, exceed
        if r == nr - 1:
            last = list(caps)
            if sum(last) != rs[r]: return
            t = np.array(rows + [last]); ntab += 1
            lp = lc - sum(lf(x) for x in t.ravel())
            if stat(t) >= s0 - 1e-9: tot += math.exp(lp); exceed += 1
            return
        for v in comps(int(rs[r]), list(caps)):
            rec_rows(r + 1, [c - x for c, x in zip(caps, v)], rows + [v])
    rec_rows(0, list(cs), [])
    return dict(p=tot, n_tables=ntab, n_as_extreme=exceed, chi2=s0)
def table_for(lab, g=gi):
    cats = sorted(set(lab)); T = np.zeros((4, len(cats)), int)
    for gg, l in zip(g, lab): T[gg, cats.index(l)] += 1
    return T
def cramer_from(T):
    n = T.sum(); E = np.outer(T.sum(1), T.sum(0)) / n; s = ((T - E) ** 2 / np.where(E > 0, E, 1)).sum(); r, c = T.shape; return math.sqrt(s / (n * (min(r, c) - 1)))
def cramer_bc(T):
    T = T[:, T.sum(0) > 0]; n = T.sum(); r, c = T.shape
    if c < 2: return 0.0
    E = np.outer(T.sum(1), T.sum(0)) / n; phi2 = ((T - E) ** 2 / E).sum() / n
    phi2c = max(0.0, phi2 - (r - 1) * (c - 1) / (n - 1)); rc = r - (r - 1) ** 2 / (n - 1); cc = c - (c - 1) ** 2 / (n - 1)
    return math.sqrt(phi2c / min(rc - 1, cc - 1))
def holm(ps):
    ps = np.array(ps); o = np.argsort(ps); out = np.zeros(len(ps)); run = 0
    for k, i in enumerate(o): run = max(run, min(1, (len(ps) - k) * ps[i])); out[i] = run
    return out
strat_res = {}
for name, arr in (('final', final), ('draft', draft)):
    pv, tabs = [], {}
    for j, m in enumerate(METR):
        T = table_for(arr[:, j]); e = exact_p(T); e['V'] = cramer_from(T); e['V_bc'] = cramer_bc(T); e['table'] = T.tolist(); e['cats'] = sorted(set(arr[:, j].tolist()))
        pv.append(e['p']); tabs[m] = e
    h = holm(pv)
    for j, m in enumerate(METR): tabs[m]['holm'] = float(h[j])
    strat_res[name] = tabs
res['strategy_exact'] = strat_res
# stratified bootstrap of V for FINAL labels: empty-category handling and bias
sidx = [np.where(gi == g)[0] for g in range(4)]
boot = {}
for j, m in enumerate(METR):
    lab = final[:, j]; V0 = cramer_from(table_for(lab)); vs, vbc, nempty, null_v = [], [], 0, []
    for _ in range(4000):
        ii = np.concatenate([rng.choice(ix, len(ix)) for ix in sidx]); l2 = lab[ii]; g2 = gi[ii]
        T = np.zeros((4, 3), int); np.add.at(T, (g2, l2), 1); k_present = int((T.sum(0) > 0).sum())
        if k_present < len(set(lab.tolist())): nempty += 1
        T2 = T[:, T.sum(0) > 0]
        v = 0.0 if T2.shape[1] < 2 else cramer_from(T2)
        vs.append(v); vbc.append(cramer_bc(T))
    # permutation-null scale of V
    for _ in range(2000):
        gp = rng.permutation(gi); null_v.append(cramer_from(table_for(lab, gp)))
    boot[m] = dict(V=V0, V_bc=cramer_bc(table_for(lab)), ci_pct=pct(vs), ci_bc=pct(vbc), median=float(np.median(vs)), mean=float(np.mean(vs)),
                   resamples_with_empty_category=nempty, B=4000, null_median=float(np.median(null_v)), null_p95=float(np.percentile(null_v, 95)))
res['V_boot'] = boot
# conclusions that change: significance flags at Holm 0.05
res['strategy_flags'] = {nm: {m: bool(strat_res[nm][m]['holm'] < 0.05) for m in METR} for nm in strat_res}
# ============ 5. sensitivity to publication year (stratified permutation) and citations ============
def strat_perm(lab, strata, Bp=100000):
    cats = sorted(set(lab)); li = np.array([cats.index(v) for v in lab]); nl = len(cats)
    def st(g):
        T = np.zeros((4, nl)); np.add.at(T, (g, li), 1); E = np.outer(T.sum(1), T.sum(0)) / len(lab); return ((T - E) ** 2 / np.where(E > 0, E, 1)).sum()
    s0 = st(gi); ex = 0; groups = [np.where(strata == s)[0] for s in sorted(set(strata))]
    for _ in range(Bp):
        g = gi.copy()
        for ix in groups: g[ix] = gi[rng.permutation(ix)]
        ex += st(g) >= s0 - 1e-9
    return dict(chi2=float(s0), B=Bp, exceed=int(ex), p=(ex + 1) / (Bp + 1))
yr_stratum = np.where(year >= 2022, 1, 0)
cite_stratum = np.where(cites >= np.median(cites), 1, 0)
res['year_strata'] = dict(counts_by_period={'<=2021': int((yr_stratum == 0).sum()), '>=2022': int((yr_stratum == 1).sum())},
                          group_by_period={g: [int(((gi == k) & (yr_stratum == 0)).sum()), int(((gi == k) & (yr_stratum == 1)).sum())] for k, g in enumerate(GR)},
                          median_citations=float(np.median(cites)),
                          group_by_cite={g: [int(((gi == k) & (cite_stratum == 0)).sum()), int(((gi == k) & (cite_stratum == 1)).sum())] for k, g in enumerate(GR)})
res['year_perm'] = {m: strat_perm(final[:, METR.index(m)], yr_stratum, 100000) for m in ('F2', 'F3', 'S1', 'S2')}
res['cite_perm'] = {m: strat_perm(final[:, METR.index(m)], cite_stratum, 100000) for m in ('F2', 'F3', 'S1', 'S2')}
res['year_perm_draft'] = {m: strat_perm(draft[:, METR.index(m)], yr_stratum, 100000) for m in ('F2', 'F3', 'S1', 'S2')}
# ============ 6. edit rates: by draft label and by initial model agreement ============
tri = {}
for lab, v in (('Low', 0), ('Medium', 1), ('High', 2)):
    msk = (draft == v); tri[f'draft_{lab}'] = dict(n=int(msk.sum()), changed=int(dis[msk].sum()), ci=wilson(int(dis[msk].sum()), int(msk.sum())) if msk.sum() else None)
for lab, msk in (('models_agree', ~inter), ('models_disagree', inter)):
    tri[lab] = dict(n=int(msk.sum()), changed=int(dis[msk].sum()), ci=wilson(int(dis[msk].sum()), int(msk.sum())))
for lab, msk in (('arb_sided_with_o4mini', armA), ('arb_sided_with_gemini', armB)):
    tri[lab] = dict(n=int(msk.sum()), changed=int(dis[msk].sum()), ci=wilson(int(dis[msk].sum()), int(msk.sum())))
# paper-cluster bootstrap CI for agree/disagree rates
for lab, msk in (('models_agree', ~inter), ('models_disagree', inter)):
    r_ = []
    for _ in range(5000):
        idx = rng.integers(0, N, N); den = msk[idx].sum(); r_.append(dis[idx][msk[idx]].sum() / den if den else np.nan)
    tri[lab]['boot_ci'] = pct(np.array(r_)[~np.isnan(r_)])
res['edit_rates'] = tri
# direction of changes by model agreement
res['edit_by_agree_final'] = {k: dict(n=int(((~inter) & (final == v)).sum()), changed=int((dis & (~inter) & (final == v)).sum()),
                                      n_dis=int((inter & (final == v)).sum()), changed_dis=int((dis & inter & (final == v)).sum())) for k, v in (('Low', 0), ('Medium', 1), ('High', 2))}
# ============ 7. rate comparison feature vs non-feature (section 5.1) ============
nf = gi != 0
res['rate_comparison'] = dict(changes_nonfeature=int(dis[nf].sum()), cells_nonfeature=int(dis[nf].size), changes_feature=int(dis[~nf].sum()), cells_feature=int(dis[~nf].size),
                              raw_ratio=float(dis[nf].sum() / dis[~nf].sum()), rate_ratio=float(dis[nf].mean() / dis[~nf].mean()))
ixf = np.where(~nf)[0]; ixn = np.where(nf)[0]; rr = []
for _ in range(10000):
    a = dis[rng.choice(ixn, len(ixn))].mean(); b = dis[rng.choice(ixf, len(ixf))].mean()
    if b > 0: rr.append(a / b)
res['rate_comparison']['rate_ratio_boot_ci'] = pct(np.array(rr)); res['rate_comparison']['n_boot_valid'] = len(rr)
json.dump(res, open(OUTJ, 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o), indent=1)
print('done')
