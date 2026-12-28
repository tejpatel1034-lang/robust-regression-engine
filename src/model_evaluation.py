"""Build the comparison table and plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .data_preprocessing import ROOT


def save_plot(name):
    plt.tight_layout()
    plt.savefig(ROOT / "outputs" / "plots" / name, dpi=150)
    plt.close()


def evaluate(searches, X_train, X_test, y_train, y_test):
    rows = []
    for name, search in searches.items():
        model = search.best_estimator_
        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({"Model": name, "CV RMSE": -search.best_score_,
                     "Train R2": model.score(X_train, y_train), "Test R2": r2_score(y_test, pred),
                     "Test MSE": mse, "Test MAE": mean_absolute_error(y_test, pred),
                     "Test RMSE": np.sqrt(mse)})
    table = pd.DataFrame(rows).set_index("Model").sort_values("CV RMSE")
    table.to_csv(ROOT / "outputs" / "evaluation_results" / "model_comparison.csv")
    print(table.round(3).to_string())

    table[["CV RMSE", "Test RMSE"]].plot.barh(title="RMSE (lower is better)")
    plt.xlabel("INR")
    save_plot("rmse_comparison.png")
    table[["Train R2", "Test R2"]].plot.barh(title="R2: train vs test")
    plt.xlabel("R2")
    save_plot("r2_comparison.png")

    best = table.index[0]
    plt.scatter(y_test, searches[best].predict(X_test), s=6)
    plt.plot([0, y_test.max()], [0, y_test.max()], "r--")
    plt.title(f"{best}: actual vs predicted")
    plt.xlabel("Actual price (INR)")
    plt.ylabel("Predicted price (INR)")
    save_plot("actual_vs_predicted.png")
    return best
