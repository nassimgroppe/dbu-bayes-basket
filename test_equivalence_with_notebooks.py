"""Stellt sicher, dass die ausgelagerten Funktionen exakt dasselbe tun wie die
ursprünglichen Notebook-Zellen (auf synthetischen Daten ausgeführt)."""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bayes_basket import backtest as bt
from bayes_basket import evaluation, features, metrics
from synthetic import make_predictions, make_prices, make_returns_wide

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def _code_cells(name):
    nb = json.loads((NB_DIR / f"{name}.ipynb").read_text(encoding="utf8"))
    return [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"], nb


def _cell(name, idx):
    nb = json.loads((NB_DIR / f"{name}.ipynb").read_text(encoding="utf8"))
    return "".join(nb["cells"][idx]["source"])


def _strip(fn: ast.FunctionDef) -> str:
    """AST ohne Docstring/Annotationen, damit nur die Logik verglichen wird."""
    fn = ast.parse(ast.unparse(fn)).body[0]
    fn.returns = None
    for a in fn.args.args:
        a.annotation = None
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant):
        fn.body = fn.body[1:]
    return ast.dump(fn)


def _function_in_notebook(nb_name, func_name):
    nb = json.loads((NB_DIR / f"{nb_name}.ipynb").read_text(encoding="utf8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == func_name:
                return node
    return None


def _function_in_module(module, func_name):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf8"))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func_name)


@pytest.mark.parametrize(
    "func",
    ["add_features", "evaluate_model", "calculate_metrics", "calculate_drawdown_series", "select_basket"],
)
def test_notebooks_import_shared_functions_instead_of_redefining(func):
    """Die Logik lebt in src/bayes_basket/. Kein Notebook darf eine eigene Kopie definieren,
    sonst laufen Notebook und getestete Funktion auseinander."""
    offenders = []
    for nb_path in sorted(NB_DIR.glob("*.ipynb")):
        nb_name = nb_path.stem
        if _function_in_notebook(nb_name, func) is not None:
            offenders.append(nb_name)
    assert offenders == [], f"{func} ist noch lokal definiert in: {offenders}"


def test_backtest_engine_matches_notebook_16_cells():
    """Führt die Original-Schleifen aus NB 16 (Zellen 6, 8, 10, 12) aus und vergleicht."""
    prices = make_prices()
    returns_wide = make_returns_wide(prices)
    preds, _ = make_predictions(prices)

    basket = returns_wide.stack().rename("Daily_Return").reset_index()  # Date, Ticker, Daily_Return
    ns = {"pd": pd, "np": np, "backtest_df": preds, "basket": basket}
    for idx in (6, 8, 10, 12):
        src = _cell("16_basket_backtesting", idx)
        # Zelle 8 kann nach dem Refactoring `from bayes_basket...` enthalten – das ist erlaubt.
        exec(compile(src, f"nb16_cell{idx}", "exec"), ns)

    result = bt.run_backtest(preds, returns_wide)

    nb_basket = ns["basket_daily_returns"]
    nb_bench = ns["benchmark_daily_returns"]
    common = nb_basket.index.intersection(nb_bench.index)
    pd.testing.assert_series_equal(result["basket"], nb_basket.loc[common], check_names=False, check_freq=False)
    pd.testing.assert_series_equal(result["benchmark"], nb_bench.loc[common], check_names=False, check_freq=False)
    assert result["rebal_dates"] == ns["rebal_dates"]


def test_metrics_equal_notebook_16_formula():
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0003, 0.01, 400))
    m = metrics.calculate_metrics(r, "x")
    assert m["Annualisierte Rendite"] == pytest.approx(r.mean() * 252)
    assert m["Sharpe-Ratio"] == pytest.approx(m["Annualisierte Rendite"] / (r.std() * np.sqrt(252)))
    dd = metrics.calculate_drawdown_series(r)
    assert dd.max() <= 0 and m["Max Drawdown"] == pytest.approx(dd.min() / 100)
