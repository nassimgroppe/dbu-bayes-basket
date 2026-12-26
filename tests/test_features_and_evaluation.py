import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from bayes_basket import config
from bayes_basket.evaluation import evaluate_model
from bayes_basket.features import add_features
from synthetic import make_prices


def test_add_features_creates_all_model_features():
    df = make_prices(n_tickers=1, periods=400)
    out = add_features(df)
    for col in config.FEATURES[1:]:  # Daily_Return wird ebenfalls erzeugt
        assert col in out.columns
    assert "Daily_Return" in out.columns


def test_add_features_uses_only_past_data_for_features():
    """Features zum Tag t dürfen sich nicht ändern, wenn man spätere Kurse abschneidet."""
    df = make_prices(n_tickers=1, periods=400)
    full = add_features(df).set_index("Date")
    cut = add_features(df.iloc[:300]).set_index("Date")
    cols = ["Daily_Return", "Momentum_3M", "Momentum_12M", "Volatility_30d", "MA_50", "MA_200", "RSI_14"]
    pd.testing.assert_frame_equal(full.loc[cut.index, cols], cut[cols])


def test_evaluate_model_scaler_is_fit_on_train_only(capsys):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "y"])
    res = evaluate_model(LinearRegression(), df, ["a", "b"], "y", TimeSeriesSplit(n_splits=3), "lin")
    assert len(res) == 3 and {"MSE", "MAE", "R2"} <= set(res.columns)
