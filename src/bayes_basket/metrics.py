"""Performance-Kennzahlen für Backtests (Notebooks 16 und 19)."""

import numpy as np


def calculate_metrics(daily_returns, name, trading_days=252):
    """Berechnet Standard-Performance-Metriken."""
    annual_return = daily_returns.mean() * trading_days
    annual_vol = daily_returns.std() * np.sqrt(trading_days)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0

    # Max Drawdown
    cumulative = (1 + daily_returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_dd = drawdown.min()

    # Sortino: nur Downside-Volatilität
    downside = daily_returns[daily_returns < 0]
    downside_vol = downside.std() * np.sqrt(trading_days) if len(downside) > 0 else 0
    sortino = annual_return / downside_vol if downside_vol > 0 else 0

    return {
        "Modell": name,
        "Annualisierte Rendite": annual_return,
        "Annualisierte Volatilität": annual_vol,
        "Sharpe-Ratio": sharpe,
        "Sortino-Ratio": sortino,
        "Max Drawdown": max_dd,
    }


def calculate_drawdown_series(daily_returns):
    """Drawdown-Zeitreihe in Prozent (0 = Allzeithoch)."""
    cumulative = (1 + daily_returns).cumprod()
    running_max = cumulative.cummax()
    return (cumulative - running_max) / running_max * 100
