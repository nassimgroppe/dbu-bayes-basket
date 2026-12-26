"""Walk-Forward-Evaluation für Regressionsmodelle (Notebook 13)."""

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def evaluate_model(model, df, feature_cols, target_col, splits, model_name=""):
    """Walk-Forward-Evaluation: Modell auf jeden Split trainieren und testen."""
    metrics_per_split = []

    for i, (train_idx, test_idx) in enumerate(splits.split(df)):
        df_train = df.iloc[train_idx]
        df_test  = df.iloc[test_idx]

        X_train = df_train[feature_cols].values
        y_train = df_train[target_col].values
        X_test  = df_test[feature_cols].values
        y_test  = df_test[target_col].values

        # Standardisierung: Scaler NUR auf Trainingsdaten fitten
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s  = scaler.transform(X_test)

        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)

        metrics_per_split.append({
            "Split":      i + 1,
            "Train_Size": len(df_train),
            "Test_Size":  len(df_test),
            "MSE":        mean_squared_error(y_test, y_pred),
            "MAE":        mean_absolute_error(y_test, y_pred),
            "R2":         r2_score(y_test, y_pred),
        })

    results_df = pd.DataFrame(metrics_per_split)
    print(f"=== {model_name} ===")
    print(results_df.round(5).to_string(index=False))
    print(f"\nMittel:  MSE={results_df['MSE'].mean():.5f}  MAE={results_df['MAE'].mean():.5f}  R²={results_df['R2'].mean():.5f}")
    print(f"Std-Abw: MSE={results_df['MSE'].std():.5f}   MAE={results_df['MAE'].std():.5f}  R²={results_df['R2'].std():.5f}")
    return results_df
