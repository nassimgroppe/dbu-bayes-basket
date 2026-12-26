#!/usr/bin/env bash
# Führt die Hauptpipeline von den Rohdaten bis zum Modellvergleich aus
# (je Notebook "Restart Kernel & Run All").
#
# Aufruf (aus dem Repo-Wurzelverzeichnis, aktivierte Umgebung):
#   bash scripts/run_pipeline.sh              # Ergebnisse nach outputs/executed/ (Originale bleiben unverändert)
#   bash scripts/run_pipeline.sh --inplace    # Notebooks im Repo mit neuen Outputs überschreiben
#   bash scripts/run_pipeline.sh --with-exploratory   # zusätzlich Notebooks 01, 02, 07
#
# Laufzeit: rund 1 Stunde (Notebook 15 ca. 18 Min, Notebook 18 ca. 6 Min; Notebook 00 braucht Internet).
set -euo pipefail

cd "$(dirname "$0")/../notebooks"

INPLACE=0
EXPLORATORY=0
for arg in "$@"; do
  case "$arg" in
    --inplace) INPLACE=1 ;;
    --with-exploratory) EXPLORATORY=1 ;;
    *) echo "Unbekannte Option: $arg" >&2; exit 2 ;;
  esac
done

MAIN=(
  00_data_acquisition_dax_mdax
  11_basket_data_cleaning
  12_basket_eda
  13_basket_modelling
  14_basket_clustering
  15_bayes_basket_optimization
  15b_out_of_sample_predictions
  16_basket_backtesting
  17_neural_network_baseline
  18_bayesian_optimization_neural_network
  19_neural_network_backtest
)
EXPLORATORY_NBS=(01_data_cleaning 02_eda 07_basket_pca_clustering)

if [ "$EXPLORATORY" -eq 1 ]; then
  # 01 braucht die Rohdaten aus 00; 02 und 07 brauchen die Ausgabe von 01
  NOTEBOOKS=(00_data_acquisition_dax_mdax "${EXPLORATORY_NBS[@]}" "${MAIN[@]:1}")
else
  NOTEBOOKS=("${MAIN[@]}")
fi

OUT_DIR="../outputs/executed"
mkdir -p "$OUT_DIR"

for nb in "${NOTEBOOKS[@]}"; do
  echo ">>> $nb"
  if [ "$INPLACE" -eq 1 ]; then
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb.ipynb"
  else
    jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output-dir "$OUT_DIR" "$nb.ipynb"
  fi
done

echo "Fertig. Alle Notebooks sind fehlerfrei durchgelaufen."
