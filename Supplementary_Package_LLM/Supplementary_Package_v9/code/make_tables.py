"""Writes CSV versions of Tables 3-10 and 12 from results_main.json / results_extra.json.
Usage: python3 make_tables.py results/results_main.json results/results_extra.json tables/"""
import csv, json, sys, os
R = json.load(open(sys.argv[1])); X = json.load(open(sys.argv[2])); out = sys.argv[3]
M = ['F1', 'F2', 'F3', 'F4', 'S1', 'S2', 'S3']
def w(name, header, rows):
    with open(os.path.join(out, name), 'w', newline='') as f:
        c = csv.writer(f); c.writerow(header); c.writerows(rows)
bm, km = R['per_metric'], R['kappa_by_metric']
w('table03_agreement_by_metric.csv', ['metric', 'agree', 'n', 'pct', 'wilson_lo', 'wilson_hi', 'kappa', 'kappa_w'],
  [[m, bm[m]['k'], 55, round(bm[m]['p'] * 100, 1), *[round(v * 100, 1) for v in bm[m]['wilson']], round(km[m]['kappa'], 3), round(km[m]['kw'], 3)] for m in M])
w('table04_kappa_targets.csv', ['target', 'estimate', 'ci_lo', 'ci_hi'],
  [[k, round(v['est'], 3), round(v['ci'][0], 3), round(v['ci'][1], 3)] for k, v in X['kappa_targets'].items()])
it, er = X['inter'], X['edit_rates']
w('table05_inter_model_arbitrator.csv', ['group', 'n', 'changed'],
  [['models_agree', er['models_agree']['n'], er['models_agree']['changed']], ['models_disagree', er['models_disagree']['n'], er['models_disagree']['changed']],
   ['arbitrator_o4mini', er['arb_sided_with_o4mini']['n'], er['arb_sided_with_o4mini']['changed']], ['arbitrator_gemini', er['arb_sided_with_gemini']['n'], er['arb_sided_with_gemini']['changed']]])
d = R['direction']['by_metric']
w('table06_direction.csv', ['metric', 'draft_higher', 'draft_lower'], [[m, d[m]['over'], d[m]['under']] for m in M])
w('table07_final_by_draft.csv', ['final', 'draft_low', 'draft_medium', 'draft_high'], [[l] + [int(v) for v in r] for l, r in zip(['Low', 'Medium', 'High'], R['kappa']['matrix'])])
sx, vb = X['strategy_exact'], X['V_boot']
w('table08_strategy_exact.csv', ['metric', 'chi2_final', 'tables', 'p_final', 'holm_final', 'p_draft', 'holm_draft', 'V', 'V_ci_lo', 'V_ci_hi'],
  [[m, sx['final'][m]['chi2'], sx['final'][m]['n_tables'], sx['final'][m]['p'], sx['final'][m]['holm'], sx['draft'][m]['p'], sx['draft'][m]['holm'], vb[m]['V'], *vb[m]['ci_pct']] for m in M])
rows = []
for m in M:
    for w_ in ('final', 'draft'):
        for g, r in zip(['Feature', 'Similarity', 'Identity', 'Hybrid'], sx[w_][m]['table']):
            rows.append([m, w_, g, *r])
w('table09_group_by_label.csv', ['metric', 'labels', 'group', 'low', 'medium', 'high'], rows)
ds = R['dis_by_strategy']; rc = X['rate_comparison']
w('table10_disagreement_by_strategy.csv', ['group', 'papers', 'disagreements', 'rate'], [[g, v['papers'], v['dis'], round(v['rate'], 4)] for g, v in ds.items()] +
  [['rate_ratio_nonfeature_vs_feature', '', '', round(rc['rate_ratio'], 3)], ['raw_count_ratio', '', '', round(rc['raw_ratio'], 3)]])
w('table12_edit_rates.csv', ['group', 'n', 'changed'], [[k, v['n'], v['changed']] for k, v in er.items()])
print('tables written to', out)
