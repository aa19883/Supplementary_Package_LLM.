"""Main re-analysis of PHILTER draft-vs-final labels: generates Tables 3-7 inputs. Deterministic; seed 20261121.
usage: python3 analysis_main.py data/philter_cells.csv results/results_main.json
Input: data/philter_cells.csv (385 rows). final = expert-validated label, draft = arbitrated LLM label."""
import json, math, csv, itertools, sys
import numpy as np
from scipy import stats
SEED = 20261121
rng = np.random.default_rng(SEED)
SRC = sys.argv[1]; OUTJ = sys.argv[2]
METR = ['F1', 'F2', 'F3', 'F4', 'S1', 'S2', 'S3']
RANK = {'L': 0, 'M': 1, 'H': 2}
LOAD = {'Low': 0, 'Medium': 1, 'High': 2}
INV = {0: 'L', 1: 'M', 2: 'H'}
cells = list(csv.DictReader(open(SRC)))
papers = []
for c in cells:
    if c['paper_label'] not in papers: papers.append(c['paper_label'])
N = len(papers); pidx = {p: i for i, p in enumerate(papers)}
D = [dict(paper=p) for p in papers]
final = np.zeros((N, 7), int); draft = np.zeros((N, 7), int); strat = np.empty(N, dtype=object); evid = {}
for c in cells:
    i, j = pidx[c['paper_label']], METR.index(c['metric'])
    final[i, j] = LOAD[c['final']]; draft[i, j] = LOAD[c['draft_arbitrated']]; strat[i] = c['strategy']; evid[(i, j)] = c['evidence_class']
strat = np.array(list(strat))
dis = (final != draft).astype(int)
assert N == 55 and len(cells) == 385
assert (dis.sum(0) == [7, 6, 4, 1, 10, 4, 8]).all()
from collections import Counter
EV = Counter(evid.values())
res = {'evidence_classes': dict(EV)}
# S3 Medium audit
res['S3_medium'] = dict(final=int((final[:, 6] == 1).sum()), draft=int((draft[:, 6] == 1).sum()),
                        draft_cells=[(D[i]['paper']) for i in range(N) if draft[i, 6] == 1])
res['medium_counts'] = {m: dict(final=int((final[:, j] == 1).sum()), draft=int((draft[:, j] == 1).sum())) for j, m in enumerate(METR)}

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d
agree = (dis == 0)
res['overall'] = dict(k=int(agree.sum()), n=int(agree.size), p=float(agree.mean()), wilson=wilson(agree.sum(), agree.size))
res['per_metric'] = {m: dict(k=int(agree[:, j].sum()), n=N, p=float(agree[:, j].mean()), wilson=wilson(agree[:, j].sum(), N)) for j, m in enumerate(METR)}
# ---- direction ----
diff = draft - final
def dircount(df):
    return int((df > 0).sum()), int((df < 0).sum()), int((abs(df) == 2).sum())
over, under, gross = dircount(diff)
res['direction'] = dict(over=over, under=under, gross=gross, adjacent=int((abs(diff) == 1).sum()),
                        sign_p=float(stats.binomtest(over, over + under, 0.5).pvalue),
                        by_metric={m: dict(over=int((diff[:, j] > 0).sum()), under=int((diff[:, j] < 0).sum())) for j, m in enumerate(METR)},
                        gross_cells=[(D[i]['paper'], METR[j], INV[final[i, j]], INV[draft[i, j]]) for i in range(N) for j in range(7) if abs(diff[i, j]) == 2])
# Holm over per-metric sign tests
sp = {m: float(stats.binomtest(res['direction']['by_metric'][m]['over'], res['direction']['by_metric'][m]['over'] + res['direction']['by_metric'][m]['under'], 0.5).pvalue) for m in METR}
o = sorted(METR, key=lambda m: sp[m]); run = 0; hp = {}
for k_, m in enumerate(o):
    run = max(run, min(1, (7 - k_) * sp[m])); hp[m] = run
res['sign_metric'] = {m: dict(p=sp[m], holm=hp[m]) for m in METR}
# paper-clustered direction: sign-flip randomisation over papers' net direction
net = (diff > 0).sum(1) - (diff < 0).sum(1)
nz = net[net != 0]
res['direction_papers'] = dict(papers_with_dis=int((dis.sum(1) > 0).sum()), net_pos=int((net > 0).sum()), net_neg=int((net < 0).sum()), net_zero_with_dis=int(((net == 0) & (dis.sum(1) > 0)).sum()))
obs = abs(nz.sum()); B = 200000
flips = rng.choice([-1, 1], size=(B, len(nz)))
ex = int((np.abs(flips @ nz) >= obs).sum())
res['direction_papers']['signflip'] = dict(stat=int(nz.sum()), B=B, exceed=ex, p=(ex + 1) / (B + 1))
ds = []
for _ in range(20000):
    idx = rng.integers(0, N, N); ds.append(((diff[idx] > 0).sum() - (diff[idx] < 0).sum()))
res['direction_papers']['boot_net_ci'] = tuple(np.percentile(ds, [2.5, 97.5]))
res['direction_papers']['net'] = int(over - under)
# ---- clustering ----
M = 7; y = 1 - dis; pbar = y.mean()
def rho_hat(y):
    n = y.shape[0]; pb = y.mean()
    msb = M * np.sum((y.mean(1) - pb) ** 2) / (n - 1); msw = np.sum(y.sum(1) - y.sum(1) ** 2 / M) / (n * (M - 1))
    return (msb - msw) / (msb + (M - 1) * msw)
rho = rho_hat(y); deff = 1 + (M - 1) * max(rho, 0); ne = N * M / deff
lo, hi = wilson(pbar * ne, ne)
bs = np.array([y[rng.integers(0, N, N)].mean() for _ in range(20000)])
rb = np.array([rho_hat(y[rng.integers(0, N, N)]) for _ in range(5000)])
res['cluster'] = dict(rho=float(rho), rho_ci=tuple(np.nanpercentile(rb, [2.5, 97.5])), deff=float(deff), n_eff=float(ne),
                      wilson_deff=(lo, hi), boot=tuple(np.percentile(bs, [2.5, 97.5])))
res['per_paper_dis_counts'] = {int(c): int((dis.sum(1) == c).sum()) for c in sorted(set(dis.sum(1)))}
# ---- Cochran Q + permutation ----
def Qstat(Y):
    Tj = Y.sum(0); Ti = Y.sum(1); T = Y.sum(); return 6 * (7 * np.sum(Tj ** 2) - T ** 2) / (7 * T - np.sum(Ti ** 2))
Q = Qstat(y); B = 100000
cnt = 0
for _ in range(B // 1000):
    Yp = np.take_along_axis(y[None].repeat(1000, 0), np.argsort(rng.random((1000, N, 7)), axis=2), axis=2)
    Tj = Yp.sum(1); Ti = Yp.sum(2); T = Yp.sum((1, 2))
    Qp = 6 * (7 * (Tj ** 2).sum(1) - T ** 2) / (7 * T - (Ti ** 2).sum(1))
    cnt += int((Qp >= Q - 1e-12).sum())
res['cochranQ'] = dict(Q=float(Q), df=6, p=float(stats.chi2.sf(Q, 6)), B=B, exceed=cnt, perm_p=(cnt + 1) / (B + 1))
# ---- pairwise McNemar + Holm + Newcombe paired CI ----
def newcombe(a, b):
    n = len(a); p1, p2 = a.mean(), b.mean(); l1, u1 = wilson(a.sum(), n); l2, u2 = wilson(b.sum(), n)
    A = int(((a == 1) & (b == 1)).sum()); Bc = int(((a == 1) & (b == 0)).sum()); C = int(((a == 0) & (b == 1)).sum()); Dd = int(((a == 0) & (b == 0)).sum())
    den = (A + Bc) * (C + Dd) * (A + C) * (Bc + Dd)
    phi = (A * Dd - Bc * C) / math.sqrt(den) if den > 0 else 0.0
    dd = p1 - p2
    L = dd - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    U = dd + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2))
    return dd, L, U, Bc, C
pairs = []
for a in range(7):
    for b in range(a + 1, 7):
        dd, L, U, b01, b10 = newcombe(y[:, a], y[:, b])
        p = stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 > 0 else 1.0
        pairs.append(dict(a=METR[a], b=METR[b], only_a=b01, only_b=b10, diff=dd, lo=L, hi=U, p=float(p)))
ps = np.array([q['p'] for q in pairs]); order = np.argsort(ps); run = 0; m = len(ps)
for rank, idx in enumerate(order):
    run = max(run, min(1, (m - rank) * ps[idx])); pairs[idx]['holm'] = float(run)
res['pairs'] = pairs
# paper-bootstrap CI for F4 - S1
j4, js1 = METR.index('F4'), METR.index('S1')
bd = [(lambda idx: y[idx, j4].mean() - y[idx, js1].mean())(rng.integers(0, N, N)) for _ in range(20000)]
res['F4_S1_boot'] = tuple(np.percentile(bd, [2.5, 97.5]))
# ---- kappa (3 categories for every metric, incl. S3) ----
def kappas(a, b, levels=3):
    Mx = np.zeros((levels, levels))
    np.add.at(Mx, (a, b), 1)
    n = Mx.sum(); po = np.trace(Mx) / n; r = Mx.sum(1) / n; c = Mx.sum(0) / n; pe = float((r * c).sum())
    kap = (po - pe) / (1 - pe) if pe < 1 else float('nan')
    w = np.array([[abs(i - j) / (levels - 1) for j in range(levels)] for i in range(levels)])
    E = np.outer(r, c); kw = 1 - (w * (Mx / n)).sum() / (w * E).sum() if (w * E).sum() > 0 else float('nan')
    return kap, kw, Mx
kap, kw, Mx = kappas(final.ravel(), draft.ravel())
bk, bw = [], []
for _ in range(5000):
    idx = rng.integers(0, N, N); a_, b_ = kappas(final[idx].ravel(), draft[idx].ravel())[:2]; bk.append(a_); bw.append(b_)
res['kappa'] = dict(kappa=float(kap), kw=float(kw), kappa_ci=tuple(np.nanpercentile(bk, [2.5, 97.5])), kw_ci=tuple(np.nanpercentile(bw, [2.5, 97.5])), matrix=Mx.tolist())
res['kappa_by_metric'] = {}
for j, m in enumerate(METR):
    a_, b_ = final[:, j], draft[:, j]
    kp, kwj, _ = kappas(a_, b_)
    bb, bu = [], []
    for _ in range(3000):
        idx = rng.integers(0, N, N); r_ = kappas(a_[idx], b_[idx]); bu.append(r_[0]); bb.append(r_[1])
    res['kappa_by_metric'][m] = dict(kappa=float(kp), kw=float(kwj), ci_unw=tuple(np.nanpercentile(bu, [2.5, 97.5])), ci_w=tuple(np.nanpercentile(bb, [2.5, 97.5])))
res['by_final'] = {lab: dict(n=int((final == v).sum()), dis=int(dis[final == v].sum())) for lab, v in RANK.items()}
res['final_dist'] = {m: {l: int((final[:, j] == v).sum()) for l, v in RANK.items()} for j, m in enumerate(METR)}
# ---- arbitrator and inter-model sensitivity ----
res['arbitrator'] = dict(gemini=67, o4=50, n=117, p=float(stats.binomtest(67, 117, 0.5).pvalue), wilson=wilson(67, 117))
inter = {}
for r_ in (0.0, float(rho), 0.1, 0.3):
    d_ = 1 + 6 * max(r_, 0); n_ = 385 / d_; l_, h_ = wilson(117 / 385 * n_, n_)
    inter[f'{r_:.3f}'] = dict(deff=d_, n_eff=n_, lo=l_, hi=h_)
res['inter_llm'] = dict(k=117, n=385, wilson=wilson(117, 385), sensitivity=inter)
# ---- sensitivity to ambiguous (figure-read) cells: exhaustive over alternative drafts ----
amb = [(i, j) for (i, j), c in evid.items() if c == 'figure-read']
K = len(amb); assert K == 19
alts = [[v for v in (0, 1, 2) if v != final[i, j]] for (i, j) in amb]
combos = np.array(list(itertools.product((0, 1), repeat=K)), dtype=np.int8)  # 2^19 x 19
base = np.zeros((3, 3))
for i in range(N):
    for j in range(7):
        if (i, j) not in set(amb):
            base[final[i, j], draft[i, j]] += 1
choice = np.array([[alts[k][c] for k, c in enumerate(row)] for row in combos[:1]])  # placeholder to fix shape below
ch = np.empty((len(combos), K), dtype=np.int8)
for k in range(K):
    ch[:, k] = np.where(combos[:, k] == 0, alts[k][0], alts[k][1])
fin_amb = np.array([final[i, j] for (i, j) in amb])
Mc = np.zeros((len(combos), 3, 3))
Mc += base
for k in range(K):
    np.add.at(Mc, (np.arange(len(combos)), fin_amb[k], ch[:, k]), 1)
n_ = Mc.sum((1, 2))[0]
po = np.trace(Mc, axis1=1, axis2=2) / n_
r_ = Mc.sum(2) / n_; c_ = Mc.sum(1) / n_
pe = (r_ * c_).sum(1); kap_all = (po - pe) / (1 - pe)
W = np.array([[abs(a - b) / 2 for b in range(3)] for a in range(3)])
num = (Mc / n_ * W).sum((1, 2)); Eo = np.einsum('ni,nj->nij', r_, c_); den = (Eo * W).sum((1, 2))
kw_all = 1 - num / den
over_all = np.zeros(len(combos)); under_all = np.zeros(len(combos)); gross_all = np.zeros(len(combos))
for k in range(K):
    d_ = ch[:, k] - fin_amb[k]; over_all += d_ > 0; under_all += d_ < 0; gross_all += np.abs(d_) == 2
bo, bu, bg = dircount(diff[[ (i,j)==a for a in [(0,0)]][0:0]]) if False else (0, 0, 0)
# fixed part (non-ambiguous disagreement cells)
fixed_o = fixed_u = fixed_g = 0
ambset = set(amb)
for i in range(N):
    for j in range(7):
        if (i, j) in ambset: continue
        d_ = diff[i, j]; fixed_o += d_ > 0; fixed_u += d_ < 0; fixed_g += abs(d_) == 2
over_all += fixed_o; under_all += fixed_u; gross_all += fixed_g
sp_all = np.array([stats.binomtest(int(a), int(a + b), 0.5).pvalue for a, b in sorted(set(zip(over_all.astype(int), under_all.astype(int))))])
res['sensitivity'] = dict(K=K, n_combos=len(combos), over=(int(over_all.min()), int(over_all.max())), under=(int(under_all.min()), int(under_all.max())),
                          gross=(int(gross_all.min()), int(gross_all.max())), kappa=(float(kap_all.min()), float(kap_all.max())),
                          kw=(float(kw_all.min()), float(kw_all.max())), sign_p=(float(sp_all.min()), float(sp_all.max())),
                          observed=dict(kappa=float(kap), kw=float(kw), over=over, under=under, gross=gross),
                          share_over_gt_under=float((over_all > under_all).mean()))
# per-metric direction bounds
pm = {}
for j, m in enumerate(METR):
    ks = [k for k, (i, jj) in enumerate(amb) if jj == j]
    fo = sum(1 for i in range(N) if (i, j) not in ambset and diff[i, j] > 0); fu = sum(1 for i in range(N) if (i, j) not in ambset and diff[i, j] < 0)
    # each ambiguous cell contributes over if alt>final else under (choice of 2 alts): bounds
    omin = fo; omax = fo; umin = fu; umax = fu
    for k in ks:
        f_ = fin_amb[k]; a0, a1 = alts[k]
        outs = [(1, 0) if a > f_ else (0, 1) for a in (a0, a1)]
        omin += min(x[0] for x in outs); omax += max(x[0] for x in outs); umin += min(x[1] for x in outs); umax += max(x[1] for x in outs)
    pm[m] = dict(n_amb=len(ks), over=(omin, omax), under=(umin, umax))
res['sensitivity']['per_metric'] = pm
# ---- strategy tests on final labels ----
GR = ['Feature', 'Similarity', 'Identity', 'Hybrid']
gi = np.array([GR.index(s) for s in strat])
def chi_stat_fast(lab, g, nl, ng):
    T = np.bincount(g * nl + lab, minlength=ng * nl).reshape(ng, nl).astype(float)
    rs = T.sum(1, keepdims=True); cs = T.sum(0, keepdims=True); E = rs * cs / T.sum()
    return ((T - E) ** 2 / E).sum()
def cramer(lab, g, nl, ng):
    s = chi_stat_fast(lab, g, nl, ng); return math.sqrt(s / (len(lab) * (min(ng, nl) - 1)))
stt = {}; pv = []
B = 200000
for j, m in enumerate(METR):
    cats = sorted(set(final[:, j])); mp = {c: k for k, c in enumerate(cats)}; lab = np.array([mp[v] for v in final[:, j]]); nl = len(cats)
    s = chi_stat_fast(lab, gi, nl, 4); df = (4 - 1) * (nl - 1)
    cnt = 0
    for _ in range(B // 2000):
        perms = np.argsort(rng.random((2000, N)), axis=1)
        gp = gi[perms]
        idx = gp * nl + lab[None, :]
        T = np.zeros((2000, 4 * nl)); np.add.at(T, (np.repeat(np.arange(2000), N), idx.ravel()), 1)
        T = T.reshape(2000, 4, nl); rs = T.sum(2, keepdims=True); cs = T.sum(1, keepdims=True); E = rs * cs / N
        with np.errstate(divide='ignore', invalid='ignore'):
            sp_ = np.nansum((T - E) ** 2 / E, axis=(1, 2))
        cnt += int((sp_ >= s - 1e-9).sum())
    V = cramer(lab, gi, nl, 4)
    vb = []
    sidx = [np.where(gi == g)[0] for g in range(4)]
    for _ in range(3000):
        ii = np.concatenate([rng.choice(ix, len(ix)) for ix in sidx])
        l2 = lab[ii]; g2 = gi[ii]
        if len(set(l2)) < 2: vb.append(0.0); continue
        cc = sorted(set(l2)); l2 = np.array([cc.index(v) for v in l2]); vb.append(cramer(l2, g2, len(cc), 4))
    stt[m] = dict(chi2=float(s), df=df, p_asym=float(stats.chi2.sf(s, df)), B=B, exceed=cnt, p_perm=(cnt + 1) / (B + 1), V=float(V), V_ci=tuple(np.percentile(vb, [2.5, 97.5])))
    pv.append((cnt + 1) / (B + 1))
pv = np.array(pv); order = np.argsort(pv); run = 0
for rank, idx in enumerate(order):
    run = max(run, min(1, (7 - rank) * pv[idx])); stt[METR[idx]]['holm'] = float(run)
res['strategy_tests'] = stt
# group distributions for F3 and S1
res['group_dist'] = {m: {g: {l: int(((final[:, METR.index(m)] == v) & (strat == g)).sum()) for l, v in RANK.items()} for g in GR} for m in ('F3', 'S1')}
# ---- disagreement by strategy (exploratory) ----
dk = dis.sum(1)
res['dis_by_strategy'] = {}
for g in GR:
    ix = np.where(strat == g)[0]
    bb = [dis[rng.choice(ix, len(ix))].mean() for _ in range(5000)]
    res['dis_by_strategy'][g] = dict(papers=len(ix), dis=int(dis[ix].sum()), rate=float(dis[ix].mean()), ci=tuple(np.percentile(bb, [2.5, 97.5])))
ix_f = np.where(strat == 'Feature')[0]; ix_n = np.where(strat != 'Feature')[0]
bd = [dis[rng.choice(ix_n, len(ix_n))].mean() - dis[rng.choice(ix_f, len(ix_f))].mean() for _ in range(10000)]
res['feature_vs_other'] = dict(diff=float(dis[ix_n].mean() - dis[ix_f].mean()), ci=tuple(np.percentile(bd, [2.5, 97.5])), other_rate=float(dis[ix_n].mean()), feat_rate=float(dis[ix_f].mean()))
# permutation tests on paper-level disagreement counts
def kw_stat(vals, g):
    return stats.kruskal(*[vals[g == k] for k in range(4)]).statistic
H0 = kw_stat(dk, gi); B = 100000; cnt = 0
for _ in range(B // 1000):
    for _k in range(1000):
        cnt += kw_stat(dk, rng.permutation(gi)) >= H0 - 1e-9
res['kw'] = dict(H=float(H0), p_asym=float(stats.kruskal(*[dk[gi == k] for k in range(4)]).pvalue), B=B, exceed=int(cnt), p_perm=(cnt + 1) / (B + 1),
                 ties=dict(distinct_values=len(set(dk)), counts={int(c): int((dk == c).sum()) for c in sorted(set(dk))}))
# leave-one-group-out and Feature vs pooled non-feature
loo = {}
for g in GR:
    keep = gi != GR.index(g); sub_g = gi[keep]; sub = dk[keep]; ks = sorted(set(sub_g)); mp = {k: n for n, k in enumerate(ks)}
    sg = np.array([mp[k] for k in sub_g]); hh = stats.kruskal(*[sub[sg == k] for k in range(len(ks))])
    loo[g] = dict(H=float(hh.statistic), p=float(hh.pvalue))
res['kw']['leave_one_out'] = loo
mw = stats.mannwhitneyu(dk[ix_n], dk[ix_f], alternative='two-sided'); res['kw']['feature_vs_other_mw'] = dict(U=float(mw.statistic), p=float(mw.pvalue))
res['kw']['fisher_any_dis'] = dict(feature=(int((dk[ix_f] > 0).sum()), len(ix_f)), other=(int((dk[ix_n] > 0).sum()), len(ix_n)),
                                   p=float(stats.fisher_exact([[int((dk[ix_f] > 0).sum()), int((dk[ix_f] == 0).sum())], [int((dk[ix_n] > 0).sum()), int((dk[ix_n] == 0).sum())]])[1]))
json.dump(res, open(OUTJ, 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o), indent=1)
print('done', json.dumps(res['evidence_classes']))
