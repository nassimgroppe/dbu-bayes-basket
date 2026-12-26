"""Zentrale Pfade und Konstanten des Projekts."""

from pathlib import Path

#: Wurzelverzeichnis des Repositories (zwei Ebenen über dieser Datei: src/bayes_basket/).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "images"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

#: Alle Zufallsprozesse (Modelle, Clustering, Sampling) nutzen diesen Seed.
RANDOM_STATE = 42

#: Strikte Hold-Out-Trennung (Notebooks 15b, 17, 18).
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"

#: Acht preisbasierte Merkmale und die Zielvariable (Rendite über 5 Handelstage).
FEATURES = [
    "Daily_Return",
    "Momentum_3M",
    "Momentum_6M",
    "Momentum_12M",
    "Volatility_30d",
    "MA_50",
    "MA_200",
    "RSI_14",
]
TARGET = "Forward_Return_1W"

#: Handelstage pro Jahr für die Annualisierung von Kennzahlen.
TRADING_DAYS = 252

#: Anzahl K-Means-Cluster (= Anzahl Aktien im Basket).
N_CLUSTERS = 6
