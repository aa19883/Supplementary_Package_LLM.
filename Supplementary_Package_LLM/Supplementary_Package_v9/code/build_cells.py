"""Build data/philter_cells.csv: one row per paper x metric (55 x 7 = 385) with provenance.
usage: python3 build_cells.py <PHILTER artifact dir> <audit csv (v2, with table13 labels)> <out csv>
Inputs: assessments.json from the source study's Zenodo record (doi:10.5281/zenodo.18199829) and the
transcription audit file (Table 13 labels read from the source paper). Output labels: Low/Medium/High."""
import json, csv, re, sys, hashlib
art_dir, audit, out = sys.argv[1], sys.argv[2], sys.argv[3]
raw = open(f'{art_dir}/assessments.json', 'rb').read()
A = json.loads(raw)
sha = hashlib.sha256(raw).hexdigest()
MM = {"f1-coverage": "F1", "f2-benign-diversity": "F2", "f3-interpretability": "F3", "f4-evaluation-thoroughness": "F4",
      "s1-concept-drift": "S1", "s2-active-attack": "S2", "s3-privacy": "S3"}
L = {'L': 'Low', 'M': 'Medium', 'H': 'High'}
norm = lambda s: re.sub(r'[^a-z]', '', s.lower().replace('{\\c{c}}', 'c').replace("{\\'a}", 'a').replace('ç', 'c').replace('á', 'a'))
idx = {}
for v in A.values():
    idx[norm(v['name'])] = v
rows = list(csv.DictReader(open(audit)))
STRAT = {'feature-based': 'Feature', 'similarity-based': 'Similarity', 'identity-based': 'Identity', 'hybrid': 'Hybrid'}
out_rows, bad = [], 0
for r in rows:
    v = idx[norm(re.sub(r'\s*\[\d+\]', '', r['paper']))]
    k = [a for a, b in MM.items() if b == r['metric']][0]
    c = v[k]; arb = c['arbitrator']; arb = arb['value'] if isinstance(arb, dict) else arb
    fin, dr = L.get(r['final_label'], r['final_label']), L.get(r['draft_label'], r['draft_label'])
    ok = (fin == c['manual']) and (dr == arb)
    bad += not ok
    out_rows.append(dict(study_key=v['key'], paper_label=r['paper'], table13_row=r['table13_row'], pdf_page=r['pdf_page'],
                         strategy=STRAT[v['category']], year=v['year'], citation_count=v['citation_count'], metric=r['metric'],
                         final=c['manual'], draft_arbitrated=arb, model_a_o4mini=c['chatgpt']['value'], model_b_gemini=c['gemini']['value'],
                         evidence_class=r['evidence_class'], transcribed_final=fin, transcribed_draft=dr, reconciled='yes' if ok else 'NO',
                         source_sha256=sha[:16]))
w = csv.DictWriter(open(out, 'w', newline=''), fieldnames=list(out_rows[0])); w.writeheader(); w.writerows(out_rows)
print(len(out_rows), 'cells;', bad, 'mismatches; artifact sha256', sha)
