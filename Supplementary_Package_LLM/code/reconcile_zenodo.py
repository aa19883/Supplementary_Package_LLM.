"""Reconcile the audit CSV with the PHILTER artifact (Zenodo doi:10.5281/zenodo.18199829).
usage: python3 reconcile_zenodo.py assessments.json philter_paper_metric_audit.csv out.csv
Final label = 'manual'; draft label = 'arbitrator' (equals the two LLM drafts when they agree)."""
import json, csv, re, sys
A = json.load(open(sys.argv[1])); rows = list(csv.DictReader(open(sys.argv[2])))
mm = {"f1-coverage":"F1","f2-benign-diversity":"F2","f3-interpretability":"F3","f4-evaluation-thoroughness":"F4",
      "s1-concept-drift":"S1","s2-active-attack":"S2","s3-privacy":"S3"}
L = {'L':'Low','M':'Medium','H':'High'}
def norm(s): return re.sub(r'[^a-z]','',s.lower().replace('{\\c{c}}','c').replace("{\\'a}",'a').replace('ç','c').replace('á','a'))
art = {}
for v in A.values():
    for k, m in mm.items():
        if k in v:
            a = v[k]['arbitrator']; a = a['value'] if isinstance(a, dict) else a
            art[(norm(v['name']), m)] = (v[k]['manual'], a, v[k]['chatgpt']['value'], v[k]['gemini']['value'], v['key'])
out, bad = [], 0
for r in rows:
    f, d, c, g, key = art[(norm(re.sub(r'\s*\[\d+\]','',r['paper'])), r['metric'])]
    ok = (L.get(r['final_label'], r['final_label']) == f) and (L.get(r['draft_label'], r['draft_label']) == d)
    bad += not ok
    r.update(zenodo_key=key, zenodo_final=f, zenodo_draft=d, zenodo_chatgpt=c, zenodo_gemini=g, zenodo_match='yes' if ok else 'NO')
    out.append(r)
w = csv.DictWriter(open(sys.argv[3], 'w', newline=''), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(len(out), 'rows;', bad, 'mismatches')
