"""Synthetische Daten im Schema der Projektdateien (nur für Tests / Smoke-Runs)."""
import numpy as np
import pandas as pd


def make_prices(n_tickers=12, start="2022-01-03", periods=900, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=periods)
    rows = []
    for k in range(n_tickers):
        ret = rng.normal(0.0004, 0.015, len(dates))
        close = 100 * np.cumprod(1 + ret)
        rows.append(pd.DataFrame({"Date": dates, "Ticker": f"T{k:02d}.DE", "Close": close}))
    return pd.concat(rows, ignore_index=True)


def make_returns_wide(prices):
    return prices.pivot(index="Date", columns="Ticker", values="Close").pct_change().dropna(how="all")


def make_predictions(prices, n_clusters=3, start="2024-01-02", seed=1, col="Predicted_Return_Bayes"):
    rng = np.random.default_rng(seed)
    tickers = sorted(prices["Ticker"].unique())
    clusters = pd.DataFrame({"Ticker": tickers, "Cluster": [i % n_clusters for i in range(len(tickers))]})
    p = prices[prices["Date"] >= start][["Date", "Ticker"]].copy()
    p[col] = rng.normal(0, 0.01, len(p))
    return p.merge(clusters, on="Ticker"), clusters
