# DBU Bayes Basket

**Machine Learning zur Konstruktion eines Aktienkorbs im DAX/MDAX: eine methodische Studie zur Effizienzmarkthypothese**

Studienarbeit im Modul *Data Analyst I* (DMI01) an der Digital Business University of Applied Sciences (DBU) Berlin.
Autor: **Nassim Groppe**, B.Sc. Data Science & Management.

---

## Worum es geht

Kann man mit Machine Learning einen Aktienkorb aus DAX- und MDAX-Titeln bauen, der einen passiven Equal-Weight-Benchmark schlägt? Das Projekt trainiert einen Random Forest und ein neuronales Netz auf acht preisbasierten Merkmalen, wählt wöchentlich aus sechs Clustern je eine Aktie aus und testet die Strategie in einem Out-of-Sample-Backtest.

**Ergebnis:** Der Random-Forest-Basket erreicht im Backtest +9,18 % gegenüber +14,94 % für den Benchmark (−5,76 Prozentpunkte). Der Unterschied ist statistisch nicht signifikant (gepaarter t-Test, p = 0,9496). Ein methodischer Fehler in der Voruntersuchung (Look-Ahead-Bias) hatte zuvor +485 % vorgetäuscht.

![Backtest: Bayes-Basket vs. Equal-Weight-Benchmark](images/backtest_rf_vs_benchmark.png)

---

## Forschungsfrage und Hypothesen

Kann eine datengetriebene Basket-Konstruktion aus DAX- und MDAX-Aktien durch Machine Learning eine belegbare Outperformance gegenüber einem passiven Equal-Weight-Benchmark erzielen, und ist dieses Ergebnis robust gegenüber der Modellwahl?

| Hypothese | Frage | Befund |
|---|---|---|
| **H₁ Prognose** | Schlägt das Modell eine naive Mittelwert-Baseline? | Nein. Out-of-Sample-R² des RF: −0,0076; Pearson r: −0,0052 (Notebook 15b). |
| **H₂ Strategie** | Schlägt der Basket den Benchmark signifikant? | Nein. +9,18 % vs. +14,94 %, p = 0,9496 (Notebook 16). |
| **H₃ Methode** | Ist Bayes'sche Optimierung der Grid Search überlegen? | Effizienter, aber ohne Prognosegewinn: 55 % weniger Laufzeit (17,5 statt 39,3 Min), CV-R² −0,0156 statt −0,0433. Beide bleiben negativ (Notebook 15). |

---

## Daten

| Dimension | Wert |
|---|---|
| Universum | 80 Aktien (DAX 40 + MDAX; von 86 Titeln wurden 6 mit Datenlücken entfernt) |
| Rohdaten | 2019-01-02 bis 2025-12-30, 142.313 Kurszeilen nach Lückenfilter |
| Modellierungsdatensatz | 120.473 Zeilen (2020-01-03 bis 2025-11-26), nach Warm-up der Indikatoren |
| Features (8) | `Daily_Return`, `Momentum_3M`, `Momentum_6M`, `Momentum_12M`, `Volatility_30d`, `MA_50`, `MA_200`, `RSI_14` |
| Ziel | `Forward_Return_1W`: Rendite über die nächsten 5 Handelstage |
| Quelle | Yahoo Finance über `yfinance` (`auto_adjust=True`: Kurse sind split- und dividendenbereinigt) |
| Hold-Out | Training bis 2023-12-31, Test ab 2024-01-01 |
| Backtest | 08.01.2024 bis 19.11.2025: 477 Handelstage, 99 wöchentliche Rebalances |

Die Daten liegen nicht im Repository, sondern werden von den Notebooks erzeugt (siehe [`data/README.md`](data/README.md)).

---

## Methodik

1. **Datenbeschaffung und -bereinigung** (Notebooks 00, 11): Download, Lückenfilter (≥ 95 % der Handelstage), Forward-Fill, Feature Engineering.
2. **Clustering** (Notebook 14): K-Means mit K = 6 auf den Renditekorrelationen, damit der Basket diversifiziert ist.
3. **Modellierung** (Notebooks 13, 15, 17, 18): Random Forest mit Grid Search und Bayes'scher Optimierung, neuronales Netz (PyTorch-Baseline und `MLPRegressor` mit Bayes'scher Optimierung). Zeitbewusste Validierung mit `TimeSeriesSplit(n_splits=5)`.
4. **Out-of-Sample-Prognosen** (Notebook 15b): Training nur bis 2023-12-31, Prognose für 2024–2025.
5. **Backtest** (Notebooks 16, 19): Wöchentlich am letzten Handelstag je ISO-Woche pro Cluster die Aktie mit der höchsten Prognose, gleichgewichtet gehalten. Halteperiode ist `(Rebalance-Tag, nächster Rebalance-Tag]`, damit kein Tag doppelt zählt. Vergleich gegen Equal-Weight über alle 80 Aktien, gepaarter t-Test auf die täglichen Renditedifferenzen.

### Ergebnisse Random Forest (Notebook 16)

| Kennzahl | RF-Basket (6 Aktien) | Equal-Weight-Benchmark |
|---|---|---|
| Total Return | +9,18 % | +14,94 % |
| Annualisierte Rendite (arithmetisch) | 7,78 % | 8,54 % |
| Annualisierte Volatilität | 25,09 % | 15,39 % |
| Sharpe-Ratio (ohne risikofreien Zins) | 0,31 | 0,55 |
| Sortino-Ratio | 0,51 | 0,80 |
| Max Drawdown | −28,11 % | −16,86 % |

Gepaarter t-Test: t = −0,0632, p = 0,9496, nicht signifikant bei α = 0,05.

Der Basket trägt etwa das 1,6-fache Risiko bei geringerer Rendite. Statistisch lässt sich daraus weder Über- noch Unterperformance belegen, bei nur 477 Beobachtungen ist die Trennschärfe des Tests begrenzt.

### Neuronales Netz (Notebooks 17–19)

| Modell | Out-of-Sample-R² |
|---|---|
| Naive Baseline (Mittelwert) | −0,000024 |
| NN-Baseline (Notebook 17) | −0,0107 |
| NN nach 30 Bayes-Iterationen (Notebook 18) | −0,0168 |

Die Optimierung wählte die größte Architektur (256-128-64) mit minimaler Regularisierung (α = 1e-5, Untergrenze des Suchraums) und verschlechterte die Out-of-Sample-Güte leicht. Das passt zum Overfitting-Muster auf Cross-Validation-Splits bei niedrigem Signal-Rausch-Verhältnis (López de Prado, 2018).

Der Backtest des NN gegen RF und Benchmark steht in Notebook 19, das beide Modelle mit derselben Engine (`src/bayes_basket/backtest.py`) unter identischen Bedingungen rechnet. Die Kennzahlen entstehen beim Ausführen und werden dort ausgegeben; die Grafik landet in `images/nn_backtest_comparison.png`.

### Look-Ahead-Bias: der Wendepunkt

Die ursprünglichen +485 % Total Return stammten aus Prognosen eines Endmodells, das auf dem **gesamten** Datensatz (2020–2025) trainiert wurde (Notebook 15). Es kannte die Test-Periode bereits, die Prognosen waren also In-Sample. Notebook 15b trainiert nur bis 2023-12-31 und liefert echte Out-of-Sample-Prognosen. Damit verschwindet die scheinbare Überrendite.

---

## Bekannte Einschränkungen

- **Survivorship Bias:** Das Universum enthält nur aktuell gelistete Titel, delistete Aktien fehlen. Das verzerrt die Ergebnisse optimistisch.
- **Keine Transaktionskosten:** Bei wöchentlichem Rebalancing würden Kosten die Ergebnisse weiter verschlechtern.
- **Hyperparameter-Suche auf dem Gesamtzeitraum:** Die `TimeSeriesSplit`-Suche in Notebook 15 lief auf 2020–2025, die letzten Folds überlappen mit dem Hold-Out. Das Restleck ist bei dem stark regularisierten Modell (`max_depth=3`, 51 Bäume) vermutlich klein.
- **Einmaliges Training:** Kein rollierendes Re-Training im Backtest-Zeitraum.
- **Nur preisbasierte Features:** Das Ergebnis betrifft die schwache Form der Markteffizienz (Fama, 1970), nicht die halbstrenge oder strenge.
- **Kurze Stichprobe:** 22 Monate und 6 Positionen geben dem Signifikanztest nur wenig Trennschärfe.
- **Datenstand:** Yahoo Finance korrigiert Kurse nachträglich. Ein neuer Download kann leicht abweichende Zahlen liefern.

---

## Repository-Struktur

```
dbu-bayes-basket/
├── README.md
├── requirements.txt            # Abhängigkeiten (Pflicht für Reproduzierbarkeit)
├── requirements-dev.txt        # zusätzlich pytest
├── pyproject.toml              # macht src/ installierbar (pip install -e .)
├── LICENSE
├── notebooks/                  # Analyse-Pipeline, in Nummernreihenfolge
│   ├── 00_data_acquisition_dax_mdax.ipynb
│   ├── 01_data_cleaning.ipynb          # explorativer Vorlauf (Gesamtuniversum)
│   ├── 02_eda.ipynb                    # explorativer Vorlauf
│   ├── 07_basket_pca_clustering.ipynb  # explorativer Vorlauf
│   ├── 11_basket_data_cleaning.ipynb
│   ├── 11b_validate_nb11_outputs.ipynb
│   ├── 12_basket_eda.ipynb
│   ├── 13_basket_modelling.ipynb
│   ├── 14_basket_clustering.ipynb
│   ├── 15_bayes_basket_optimization.ipynb
│   ├── 15b_out_of_sample_predictions.ipynb
│   ├── 16_basket_backtesting.ipynb
│   ├── 17_neural_network_baseline.ipynb
│   ├── 18_bayesian_optimization_neural_network.ipynb
│   └── 19_neural_network_backtest.ipynb
├── src/bayes_basket/           # wiederverwendbare, getestete Funktionen
│   ├── config.py               # Pfade und Konstanten
│   ├── features.py             # Feature Engineering (NB 11)
│   ├── evaluation.py           # Walk-Forward-Evaluation (NB 13)
│   ├── metrics.py              # Sharpe, Sortino, Drawdown (NB 16, 19)
│   └── backtest.py             # Basket-Auswahl und Backtest-Engine (NB 16, 19)
├── tests/                      # pytest, u. a. Abgleich mit den Original-Notebookzellen
├── scripts/run_pipeline.sh     # führt die Notebooks der Reihe nach aus
├── data/{raw,processed}/       # werden von den Notebooks befüllt (nicht versioniert)
├── models/                     # trainierte Modelle (nicht versioniert)
├── outputs/                    # erzeugte Abbildungen und Reports (nicht versioniert)
└── images/                     # Abbildungen für README und Bericht
```

Die Notebook-Nummern 03–06 und 08–10 sind nicht vergeben.

---

## Installation und Ausführung

### Voraussetzungen

- Python 3.12 empfohlen (damit getestet: Unit-Tests und Smoke-Läufe der Notebooks). `pyproject.toml` erlaubt ab 3.9; ältere Versionen sind mit den gepinnten Paketen nicht vollständig geprüft.
- ca. 2 GB freier Speicherplatz, für Notebook 00 eine Internetverbindung

### Installation

```bash
git clone https://github.com/nassimgroppe/dbu-bayes-basket.git
cd dbu-bayes-basket

python3 -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .                    # optional: macht `bayes_basket` überall importierbar
```

Ohne `pip install -e .` funktioniert es trotzdem: Die Notebooks greifen dann automatisch auf `../src` zu.

### Notebooks ausführen

Die Hauptpipeline läuft in dieser Reihenfolge, jedes Notebook ist von oben nach unten ausführbar (*Restart Kernel & Run All*):

```
00 → 11 → 12 → 13 → 14 → 15 → 15b → 16 → 17 → 18 → 19
```

Die Notebooks 01, 02 und 07 sind ein explorativer Vorlauf auf dem Gesamtuniversum und für die Ergebnisse nicht nötig (Reihenfolge dort: `00 → 01 → 02 → 07`).

Alles auf einmal (Laufzeit rund 1 Stunde, davon Notebook 15 ca. 18 Min und Notebook 18 ca. 6 Min):

```bash
bash scripts/run_pipeline.sh                      # Ergebnisse nach outputs/executed/
bash scripts/run_pipeline.sh --inplace            # Notebooks im Repo überschreiben
bash scripts/run_pipeline.sh --with-exploratory   # zusätzlich 01, 02, 07
```

Hinweis: Notebook 18 findet das Projektverzeichnis über den Ordner `data/processed`. Der Ordner liegt im Repository (`.gitkeep`), bitte nicht löschen.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Die Tests prüfen, dass die ausgelagerten Funktionen exakt dasselbe tun wie die ursprünglichen Notebook-Zellen (u. a. die komplette Backtest-Schleife aus Notebook 16, auf synthetischen Daten), dass keine Handelstage doppelt gezählt werden und dass Features nur Vergangenheitsdaten nutzen.

### Reproduzierbarkeit

Alle Zufallsprozesse nutzen `random_state = 42`; in Notebook 17 sind zusätzlich die NumPy- und PyTorch-Seeds gesetzt. Rechenergebnisse können sich zwischen Plattformen und Bibliotheksversionen in den letzten Nachkommastellen unterscheiden. Die gepinnten Versionen stehen in `requirements.txt`.

**Berichtszahlen und Neulauf:** Die Zahlen in Bericht, Präsentation und im gespeicherten Notebook 16 stammen aus dem ursprünglichen Lauf (Backtest-Ergebnis Basket +9,18 % gegen Benchmark +14,94 %). Dessen Cluster-Zuordnung (Größen 21/16/4/19/7/13), Prognosedateien und der leicht ältere Datenstand (120.480 statt 120.473 Zeilen) sind nicht mehr vorhanden. Die im Repository liegenden Dateien stammen aus einem Neulauf im Dezember 2026. Der Random Forest (Notebook 15b) reproduziert sich dabei exakt (OOS-R² −0,0076). Notebook 14 (K = 6) liefert aber andere Gruppen (24/15/4/20/7/10), und die Bayes-Suche des neuronalen Netzes (Notebook 18) findet auf dieser Plattform eine andere Architektur (OOS-R² −0,0126 statt −0,0168). Ein Neulauf von Notebook 16 und das ausgeführte Notebook 19 zeigen daher **Basket +16,26 % gegen Benchmark +14,12 %** (p = 0,81), das neuronale Netz liegt bei +18,59 % (p = 0,75), NN gegen RF p = 0,97. Mit den im Bericht genannten NN-Hyperparametern (256-128-64, α = 1e-5) ergab ein ad hoc gerechneter Kontrolllauf +4,1 % (p = 0,72). Das Vorzeichen der Differenz zum Markt hängt bei sechs Positionen also an Cluster-Zuordnung und Modellfit; **statistisch signifikant ist in keinem Lauf ein Unterschied zum Markt.**

---

## Credits

**Autor:** Nassim Groppe, [GitHub](https://github.com/nassimgroppe), [LinkedIn](https://www.linkedin.com/in/nassim-groppe)

**Daten:** Yahoo Finance, abgerufen über [`yfinance`](https://github.com/ranaroussi/yfinance).

**Software:** pandas, NumPy, SciPy, scikit-learn, scikit-optimize, PyTorch, Matplotlib, seaborn, ydata-profiling, Jupyter.

**Literatur:**
- Fama, E. F. (1970). *Efficient Capital Markets: A Review of Theory and Empirical Work.* Journal of Finance, 25(2), 383–417.
- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley.
- Snoek, J., Larochelle, H., & Adams, R. P. (2012). *Practical Bayesian Optimization of Machine Learning Algorithms.* NeurIPS 2012.

### Eingesetzte KI-Werkzeuge

- **Claude (Anthropic; Sonnet 4.5 und 5.5):** sprachliche Überarbeitung der Reflexion, methodische Diskussion, Strukturierung der Präsentation, Aufbereitung des Repositories (Struktur, Tests, README)
- **Claude Code:** Refactoring von Notebook-Zellen, Debugging bei `scikit-optimize`, Code-Kommentierung
- **Anara:** Literaturrecherche und Zitationsprüfung

Alle inhaltlichen und methodischen Entscheidungen stammen vom Autor. Die ausführliche Dokumentation steht in der KI-Dokumentation der Studienarbeit.

---

## Lizenz

Code und Notebooks stehen unter der [MIT-Lizenz](LICENSE). Die Studienarbeit selbst unterliegt dem Urheberrecht des Autors.
