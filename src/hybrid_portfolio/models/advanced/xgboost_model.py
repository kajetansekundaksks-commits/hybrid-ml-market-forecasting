"""
XGBoost Models:
- Regression: predict future return
- Classification: predict direction
"""

from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, roc_auc_score
import numpy as np


# ===============================
# XGBOOST REGRESSION
# ===============================

class XGBoostReturnModel:
    def __init__(self):
        self.model = XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            tree_method="hist"
        )

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        preds = self.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        return {"rmse": rmse, "mae": mae}


# ===============================
# XGBOOST CLASSIFIER
# ===============================

class XGBoostDirectionModel:
    def __init__(self):
        self.model = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
            tree_method="hist"
        )

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        probs = self.model.predict_proba(X)
        if probs.ndim == 2:
            return probs[:, 1]
        return probs

    def evaluate(self, X_test, y_test):
        preds = self.predict(X_test)
        probs_raw = self.predict_proba(X_test)

        if probs_raw.ndim == 2:
            probs = probs_raw[:, 1]
        else:
            probs = probs_raw

        accuracy = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        return {"accuracy": accuracy, "roc_auc": auc}

# ================================================
# WRAPPER: Unified interface for XGBoost models
# ================================================

class XGBoostModels:
    def __init__(self):
        self.regressor = XGBoostReturnModel()
        self.classifier = XGBoostDirectionModel()

    def fit(self, X_train, y_reg_train, y_class_train):
        """
        Fit both regression and classification models.
        """
        print("[XGB] Training regression model...")
        self.regressor.fit(X_train, y_reg_train)

        print("[XGB] Training classification model...")
        self.classifier.fit(X_train, y_class_train)

    def predict_return(self, X):
        return self.regressor.predict(X)

    def predict_direction(self, X):
        return self.classifier.predict(X)

    def predict_proba(self, X):
        """
        Returns probability of upward move.
        """
        return self.classifier.predict_proba(X)
