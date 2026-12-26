"""Feature Engineering je Aktie (Notebook 11)."""

import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fügt einer einzelnen Aktie alle Features hinzu."""
    df = df.sort_values("Date").copy()

    # Close bevorzugen; Adj_Close nur wenn tatsächlich Werte vorhanden
    if "Adj_Close" in df.columns and df["Adj_Close"].notna().any():
        adj = "Adj_Close"
    else:
        adj = "Close"

    # Returns
    df["Daily_Return"] = df[adj].pct_change()
    df["Log_Return"]   = np.log(df[adj] / df[adj].shift(1))

    # Momentum
    df["Momentum_3M"]  = df[adj].pct_change(periods=63)
    df["Momentum_6M"]  = df[adj].pct_change(periods=126)
    df["Momentum_12M"] = df[adj].pct_change(periods=252)

    # Realisierte Volatilität (annualisiert)
    df["Volatility_30d"] = df["Daily_Return"].rolling(30).std() * np.sqrt(252)

    # Moving Averages
    df["MA_50"]  = df[adj].rolling(50).mean()
    df["MA_200"] = df[adj].rolling(200).mean()

    # RSI 14
    delta = df[adj].diff()
    gain  = delta.where(delta > 0, 0).rolling(14).mean()
    loss  = -delta.where(delta < 0, 0).rolling(14).mean()
    rs    = gain / loss
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # ZIELVARIABLE: Forward Return über 21 Handelstage (~1 Monat)
    df["Forward_Return_1M"] = df[adj].pct_change(periods=21).shift(-21)

    return df
