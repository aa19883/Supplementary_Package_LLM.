#!/usr/bin/env bash
# Regenerates all results and table CSVs from data/philter_cells.csv (about 1 minute).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results tables
python3 -I code/analysis_main.py data/philter_cells.csv results/results_main.json
python3 -I code/analysis_extra.py data/philter_cells.csv results/results_extra.json
python3 -I code/make_tables.py results/results_main.json results/results_extra.json tables/
