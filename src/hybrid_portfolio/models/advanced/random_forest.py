"""
Random Forest Models:
- Regression: predict 7-day future return
- Classification: predict direction (up/down)
"""

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, roc_auc_score
import numpy as np


# ===============================
# RANDOM FOREST REGRESSOR
# ===============================

class RandomForestReturnModel:
    def __init__(self, n_estimators=300, max_depth=None, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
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
# RANDOM FOREST CLASSIFIER
# ===============================

class RandomForestDirectionModel:
    def __init__(self, n_estimators=300, max_depth=None, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def evaluate(self, X_test, y_test):
        preds = self.predict(X_test)
        probs = self.predict_proba(X_test)

        accuracy = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        return {"accuracy": accuracy, "roc_auc": auc}
