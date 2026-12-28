"""Tune every model with 5-fold CV and save the best one.

Run from the project folder:  python -m src.model_training
"""
import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .data_preprocessing import ROOT, SEED, load_split
from .model_evaluation import evaluate


def scaled(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def svr(kernel):
    return TransformedTargetRegressor(regressor=scaled(SVR(kernel=kernel)),
                                      transformer=StandardScaler())


def model_grids():
    p = "regressor__model__"
    return {
        "Linear": (scaled(LinearRegression()), {}),
        "Ridge": (scaled(Ridge()), {"model__alpha": np.logspace(-3, 4, 30)}),
        "Lasso": (scaled(Lasso(max_iter=50000)), {"model__alpha": np.logspace(1, 7, 30)}),
        "Decision Tree": (DecisionTreeRegressor(random_state=SEED),
                          {"max_depth": [4, 6, 8, 10, 12, None],
                           "min_samples_split": [2, 10, 30],
                           "min_samples_leaf": [1, 5, 10, 20]}),
        "Random Forest": (RandomForestRegressor(n_estimators=100, random_state=SEED),
                          {"max_depth": [12, None], "min_samples_leaf": [1, 3],
                           "max_features": [0.5, 1.0]}),
        "SVR Linear": (svr("linear"), {p + "C": [0.1, 1, 10], p + "epsilon": [0.05, 0.1, 0.2]}),
        "SVR Poly": (svr("poly"), {p + "C": [0.1, 1, 10], p + "gamma": [0.03, 0.1],
                                   p + "epsilon": [0.1]}),
        "SVR RBF": (svr("rbf"), {p + "C": [1, 10, 100], p + "gamma": [0.003, 0.01, 0.03],
                                 p + "epsilon": [0.05, 0.1]}),
    }


def main():
    X_train, X_test, y_train, y_test = load_split()
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    searches = {}
    for name, (est, grid) in model_grids().items():
        search = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        searches[name] = search.fit(X_train, y_train)
        print("Trained", name)
    best = evaluate(searches, X_train, X_test, y_train, y_test)
    joblib.dump(searches[best].best_estimator_, ROOT / "models" / "best_regression_model.pkl", compress=3)
    print("Best model:", best)


if __name__ == "__main__":
    main()
