import numpy as np
import pandas as pd
import pytest

from bayes_basket import backtest as bt
from synthetic import make_predictions, make_prices, make_returns_wide


@pytest.fixture(scope="module")
def setup():
    prices = make_prices()
    returns_wide = make_returns_wide(prices)
    preds, clusters = make_predictions(prices)
    return returns_wide, preds, clusters


def test_weekly_rebalance_is_last_trading_day_of_iso_week():
    dates = pd.bdate_range("2024-01-01", "2024-03-29")
    rebal = bt.weekly_rebalance_dates(dates)
    assert all(pd.Timestamp(d).weekday() == 4 for d in rebal)  # alles Freitage (keine Feiertage im Test)
    assert len(rebal) == len(set(pd.Timestamp(d).isocalendar()[:2] for d in dates))


def test_select_basket_one_ticker_per_cluster_with_highest_prediction(setup):
    _, preds, _ = setup
    day = preds["Date"].iloc[len(preds) // 2]
    sel = bt.select_basket(preds, day)
    assert sel["Cluster"].is_unique
    day_df = preds[preds["Date"] == day]
    for _, row in sel.iterrows():
        best = day_df[day_df["Cluster"] == row["Cluster"]]["Predicted_Return_Bayes"].max()
        assert row["Predicted_Return_Bayes"] == pytest.approx(best)


def test_select_basket_returns_none_without_predictions(setup):
    _, preds, _ = setup
    assert bt.select_basket(preds, pd.Timestamp("1999-01-01")) is None


def test_holding_windows_do_not_overlap_and_exclude_rebalance_day(setup):
    returns_wide, preds, _ = setup
    res = bt.run_backtest(preds, returns_wide)
    idx = res["basket"].index
    assert idx.is_unique, "kein Handelstag darf doppelt gezählt werden"
    assert res["rebal_dates"][0] not in idx, "der erste Rebalance-Tag selbst hat keine Position"
    assert idx.min() > res["rebal_dates"][0] and idx.max() <= res["rebal_dates"][-1]


def test_benchmark_and_basket_share_index(setup):
    returns_wide, preds, _ = setup
    res = bt.run_backtest(preds, returns_wide)
    assert res["basket"].index.equals(res["benchmark"].index)


def test_perfect_foresight_beats_benchmark():
    """Plausibilitätscheck: Wer die tatsächliche Folgerendite kennt, muss den Benchmark schlagen."""
    prices = make_prices(n_tickers=12, seed=5)
    rw = make_returns_wide(prices)
    preds, _ = make_predictions(prices)
    # Orakel: Prognose = tatsächliche Rendite der Folgewoche (5 Handelstage)
    fwd = prices.sort_values(["Ticker", "Date"]).groupby("Ticker")["Close"].transform(lambda s: s.shift(-5) / s - 1)
    oracle = prices.assign(fwd=fwd)[["Date", "Ticker", "fwd"]]
    preds = preds.merge(oracle, on=["Date", "Ticker"]).dropna()
    preds["Predicted_Return_Bayes"] = preds["fwd"]
    res = bt.run_backtest(preds, rw)
    assert bt.total_return_pct(res["basket"]) > bt.total_return_pct(res["benchmark"])


def test_paired_ttest_zero_difference():
    s = pd.Series(np.random.default_rng(0).normal(0, 0.01, 200), index=pd.bdate_range("2024-01-01", periods=200))
    t, p = bt.paired_ttest(s + 0.0, s)
    assert (np.isnan(t) or t == 0) and (np.isnan(p) or p == 1)


def test_total_return_pct():
    assert bt.total_return_pct(pd.Series([0.1, 0.1])) == pytest.approx(21.0)
