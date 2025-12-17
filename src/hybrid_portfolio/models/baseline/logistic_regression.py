"""
Baseline classification model: Logistic Regression.

Predicts target_direction_7d (1 = up, 0 = down).
"""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score


class LogisticRegressionModel:
    def __init__(self):
        # Use balanced weights because markets often have imbalance
        self.model = LogisticRegression(max_iter=200, class_weight="balanced")

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]  # probability of class 1

    def evaluate(self, X_test, y_test):
        preds = self.predict(X_test)
        probs = self.predict_proba(X_test)

        accuracy = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)

        return {
            "accuracy": accuracy,
            "roc_auc": auc,
        }
