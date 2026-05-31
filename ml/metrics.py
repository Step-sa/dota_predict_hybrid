# ml/metrics.py
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

class ModelEvaluator:

    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        return {
            "Accuracy": round(accuracy_score(y_true, y_pred), 3),
            "Precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
            "Recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
            "F1": round(f1_score(y_true, y_pred, zero_division=0), 3),
            "ROC-AUC": round(roc_auc_score(y_true, y_pred), 3),
        }

    @staticmethod
    def print_metrics(model_name: str, metrics: dict):
        print(f"--- {model_name} ---")
        for k, v in metrics.items():
            print(f"  {k:<10}: {v}")
        print()