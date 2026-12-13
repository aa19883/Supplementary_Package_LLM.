# Supplementary package v9: re-analysis of PHILTER draft-final agreement

Reviewer-accessible package for "A Descriptive Re-analysis of Draft-Final Agreement and Disagreement Structure in PHILTER".

| Item | Location |
|---|---|
| 385 paired labels with stable study keys, strategy, year, citations, final / arbitrated / per-model labels, evidence class, provenance and reconciliation flag | data/philter_cells.csv |
| Transcription audit file (Table 13 row and page) | data/philter_paper_metric_audit_v2.csv |
| Reconciliation report and source-artifact version (doi:10.5281/zenodo.18199829, SHA-256) | reconciliation/reconciliation_report.md |
| Minimal categorical inputs for every model-level analysis | the same philter_cells.csv (columns final, draft_arbitrated, model_a_o4mini, model_b_gemini, strategy, year, citation_count) |
| Scripts generating the results | code/analysis_main.py, code/analysis_extra.py, code/make_tables.py |
| Cell builder from the Zenodo artifact | code/build_cells.py, code/reconcile_zenodo.py |
| Pinned environment | requirements.txt (Python 3.13.18, numpy 2.5.3, scipy 1.18.1) |
| Results and table CSVs (Tables 3-10, 12) | results/, tables/ |
| 18-cell audit (Table 11) | data/audit_18_cells.csv |

Run `./run_all.sh` (about one minute) to regenerate results/ and tables/ from data/philter_cells.csv. Seeds are fixed (20261121 main, 20261122 additional) and the regenerated additional results were byte-identical in content to the shipped ones.

Notes. The study key is the key used in the source artifact (assessments.json). Table 11 is a single-reader classification of released records, so it is a data file, not a script output. The 18-cell audit file lists papers by the labels used in the paper. The earlier protocol material is not part of this package.
