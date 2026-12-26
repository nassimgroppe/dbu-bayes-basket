# Daten

Im Repository liegen der Modellierungsdatensatz `processed/basket_features.parquet` (ca. 16 MB) und die kleinen Zwischenergebnisse `clusters.parquet` und `predictions_*.parquet`. Damit laufen die Notebooks 12 bis 19 ohne Neudownload von Yahoo Finance durch (Stand: Neulauf Dezember 2026). Die übrigen Dateien (Rohdaten, bereinigte Kurse, `basket_full.parquet`) werden von den Notebooks 00, 01 und 11 erzeugt und sind per `.gitignore` ausgeschlossen. Die Kursdaten stammen von Yahoo Finance und dienen hier nur der Lehre.
Die Ordner `raw/` und `processed/` werden von den Notebooks befüllt.

| Datei | Erzeugt von | Inhalt |
|---|---|---|
| `raw/dax_mdax_prices_2019_2025.parquet` | Notebook 00 | Tageskurse DAX/MDAX (Yahoo Finance via `yfinance`), 86 Ticker, 2019-01-02 bis 2025-12-30 |
| `raw/dax_mdax_fundamentals.csv` | Notebook 00 | Fundamentaldaten je Ticker (Snapshot) |
| `processed/prices_cleaned.parquet`, `fundamentals_cleaned.csv` | Notebook 01 | Bereinigte Daten für die explorative Analyse (Notebooks 02, 07) |
| `processed/basket_full.parquet`, `basket_features.parquet` | Notebook 11 | 80 Aktien nach Lückenfilter; Features und Zielvariablen (Modellierungsdatensatz: 120.473 Zeilen) |
| `processed/clusters.parquet` | Notebook 14 | K-Means-Cluster je Ticker, K = 6 (bewusst gewählt; Silhouetten-Optimum wäre K = 2) |
| `processed/predictions_bayes.parquet` | Notebook 15 | Prognosen des Endmodells auf allen Daten (**In-Sample**, nur für den Look-Ahead-Vergleich) |
| `processed/predictions_bayes_oos.parquet` | Notebook 15b | Out-of-Sample-Prognosen Random Forest (Training bis 2023-12-31) |
| `processed/predictions_nn_oos.parquet` | Notebook 17 | Out-of-Sample-Prognosen NN-Baseline |
| `processed/predictions_nn_bayes_oos.parquet` | Notebook 18 | Out-of-Sample-Prognosen optimiertes NN |

**Hinweis zu Yahoo Finance:** Kursdaten werden nachträglich korrigiert (Splits, Dividenden). Ein erneuter Download in Notebook 00
kann daher geringfügig andere Kurse und damit leicht abweichende Kennzahlen liefern als die im Bericht genannten.
Die im Bericht und in den gespeicherten Notebook-Outputs genannten Werte stammen aus dem Download vom Entstehungszeitraum der Arbeit.
