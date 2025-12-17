"""
Optuna hyperparameter tuning for XGBoost models
- Regression (predicting future return)
- Classification (predicting direction)
"""

import optuna
import numpy as np
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import train_test_split


# ========================
# REGRESSION TUNING
# ========================

def tune_xgb_regression(X, y, n_trials=40):
    def objective(trial):

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist"
        }

        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        model = XGBRegressor(**params)
        model.fit(X_train, y_train)

        preds = model.predict(X_valid)
        rmse = np.sqrt(mean_squared_error(y_valid, preds))

        return rmse

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    return study.best_params, study.best_value


# ========================
# CLASSIFICATION TUNING
# ========================

def tune_xgb_classification(X, y, n_trials=40):
    def objective(trial):

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
            "random_state": 42,
            "n_jobs": -1,
            "eval_metric": "logloss",
            "tree_method": "hist"
        }

        X_train, X_valid, y_train, y_valid = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )

        model = XGBClassifier(**params)
        model.fit(X_train, y_train)

        probs = model.predict_proba(X_valid)[:, 1]
        auc = roc_auc_score(y_valid, probs)

        return auc  # maximize

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    return study.best_params, study.best_value
