"""Basket-Auswahl und Backtest-Engine.

Die Logik entspricht Zelle für Zelle dem Backtest in Notebook 16
(Random Forest) und wird von Notebook 19 (Neuronales Netz) wiederverwendet.
Dadurch laufen beide Modelle garantiert unter denselben Bedingungen:

* Rebalancing am letzten Handelstag jeder ISO-Kalenderwoche
* Halteperiode ``(Rebalance-Tag, nächster Rebalance-Tag]`` – der Rebalance-Tag
  selbst zählt nicht mit, damit kein Handelstag doppelt gezählt wird
* gleichgewichteter Basket (ein Titel je Cluster, höchste Prognose)
* Benchmark: gleichgewichtetes Portfolio aller Aktien im Datensatz
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
from scipy import stats


def weekly_rebalance_dates(dates) -> List[pd.Timestamp]:
    """Letzter Handelstag jeder ISO-Kalenderwoche."""
    frame = pd.Series(sorted(pd.unique(dates))).to_frame("Date")
    iso = pd.to_datetime(frame["Date"]).dt.isocalendar()
    frame["Week"] = iso.week
    frame["Year"] = iso.year
    return frame.groupby(["Year", "Week"]).last().reset_index()["Date"].tolist()


def select_basket(df: pd.DataFrame, rebal_date, pred_col: str = "Predicted_Return_Bayes"):
    """Wählt für ein Rebalancing-Datum den Basket aus.

    Pro Cluster wird die Aktie mit der höchsten Renditeprognose genommen.
    Gibt ``None`` zurück, wenn für den Tag keine Prognosen vorliegen.
    """
    day_data = df[df["Date"] == rebal_date].copy()

    if len(day_data) == 0:
        return None

    selected = (
        day_data
        .sort_values(pred_col, ascending=False)
        .groupby("Cluster")
        .first()
        .reset_index()
    )

    return selected[["Cluster", "Ticker", pred_col]]


def build_basket_history(df: pd.DataFrame, rebal_dates, pred_col: str = "Predicted_Return_Bayes") -> pd.DataFrame:
    """Basket-Zusammensetzung an allen Rebalancing-Tagen (long format)."""
    selections = []
    for rebal_date in rebal_dates:
        daily_basket = select_basket(df, rebal_date, pred_col)
        if daily_basket is not None and len(daily_basket) > 0:
            daily_basket["RebalDate"] = rebal_date
            selections.append(daily_basket)
    return pd.concat(selections, ignore_index=True)


def basket_daily_returns(basket_history: pd.DataFrame, returns_wide: pd.DataFrame, rebal_dates) -> pd.Series:
    """Tagesrenditen des gleichgewichteten Baskets über alle Halteperioden."""
    period_returns = []

    for i in range(len(rebal_dates) - 1):
        start_date = rebal_dates[i]
        end_date = rebal_dates[i + 1]

        basket_at_start = basket_history[basket_history["RebalDate"] == start_date]
        if len(basket_at_start) == 0:
            continue

        available = [t for t in basket_at_start["Ticker"].tolist() if t in returns_wide.columns]
        if not available:
            continue

        window = returns_wide.loc[
            (returns_wide.index > start_date) & (returns_wide.index <= end_date),
            available,
        ]
        period_returns.append(window.mean(axis=1))

    return pd.concat(period_returns).dropna()


def benchmark_daily_returns(returns_wide: pd.DataFrame, like: pd.Series) -> pd.Series:
    """Equal-Weight-Benchmark über alle Aktien, auf den Zeitraum von ``like`` begrenzt."""
    return returns_wide.mean(axis=1).loc[like.index.min():like.index.max()]


def run_backtest(
    predictions: pd.DataFrame,
    returns_wide: pd.DataFrame,
    pred_col: str = "Predicted_Return_Bayes",
    rebal_dates: Optional[list] = None,
) -> dict:
    """Kompletter Backtest für eine Spalte mit Renditeprognosen.

    Parameters
    ----------
    predictions : DataFrame mit Spalten ``Date``, ``Ticker``, ``Cluster`` und ``pred_col``
    returns_wide : Tagesrenditen, Index = Datum, Spalten = Ticker
    pred_col : Name der Prognosespalte
    rebal_dates : optional; Standard = wöchentlich aus den Daten von ``predictions``.
        Für einen fairen Modellvergleich dieselbe Liste an beide Modelle übergeben.

    Returns
    -------
    dict mit ``basket``, ``benchmark`` (beide auf gemeinsamem Datumsindex),
    ``basket_history`` und ``rebal_dates``.
    """
    if rebal_dates is None:
        rebal_dates = weekly_rebalance_dates(predictions["Date"].unique())

    history = build_basket_history(predictions, rebal_dates, pred_col)
    basket = basket_daily_returns(history, returns_wide, rebal_dates)
    benchmark = benchmark_daily_returns(returns_wide, basket)

    common = basket.index.intersection(benchmark.index)
    return {
        "basket": basket.loc[common],
        "benchmark": benchmark.loc[common],
        "basket_history": history,
        "rebal_dates": rebal_dates,
    }


def total_return_pct(daily_returns: pd.Series) -> float:
    """Kumulierte Gesamtrendite in Prozent."""
    return ((1 + daily_returns).prod() - 1) * 100


def paired_ttest(basket: pd.Series, benchmark: pd.Series):
    """Gepaarter t-Test auf die täglichen Renditedifferenzen (H0: Mittelwert = 0)."""
    common = basket.index.intersection(benchmark.index)
    diff = (basket.loc[common] - benchmark.loc[common]).dropna()
    t_stat, p_value = stats.ttest_1samp(diff, 0)
    return float(t_stat), float(p_value)
