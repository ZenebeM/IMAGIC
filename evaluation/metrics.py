"""
Evaluation metrics for DIME-Net
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, auc, precision_recall_curve, roc_curve,
    confusion_matrix, cohen_kappa_score, matthews_corrcoef
)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: Optional[np.ndarray] = None,
    average: str = "macro"
) -> Dict[str, float]:
    """
    Calculate comprehensive evaluation metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_probs: Predicted probabilities (for AUC calculation)
        average: Averaging method for multi-class metrics
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Basic classification metrics
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, average=average, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, average=average, zero_division=0)
    metrics["f1_score"] = f1_score(y_true, y_pred, average=average, zero_division=0)
    
    # Additional metrics
    metrics["kappa"] = cohen_kappa_score(y_true, y_pred)
    metrics["mcc"] = matthews_corrcoef(y_true, y_pred)
    
    # AUC metrics if probabilities are provided
    if y_probs is not None:
        n_classes = y_probs.shape[1] if len(y_probs.shape) > 1 else 2
        
        if n_classes == 2:
            # Binary classification
            if len(y_probs.shape) > 1:
                y_probs_binary = y_probs[:, 1]
            else:
                y_probs_binary = y_probs
            
            metrics["auc_roc"] = roc_auc_score(y_true, y_probs_binary)
            
            # Precision-Recall AUC
            precision, recall, _ = precision_recall_curve(y_true, y_probs_binary)
            metrics["auc_pr"] = auc(recall, precision)
        else:
            # Multi-class classification
            y_true_binarized = np.eye(n_classes)[y_true]
            
            # One-vs-rest AUC
            metrics["auc_roc"] = roc_auc_score(
                y_true_binarized, y_probs, average=average, multi_class="ovr"
            )
    
    return metrics


def calculate_confusion_matrix_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, np.ndarray]:
    """
    Calculate confusion matrix and related metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of classes
    
    Returns:
        Dictionary with confusion matrix and per-class metrics
    """
    n_classes = len(np.unique(y_true))
    
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(n_classes)]
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Per-class metrics
    per_class_metrics = {}
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        
        per_class_metrics[class_names[i]] = {
            "precision": tp / (tp + fp) if (tp + fp) > 0 else 0,
            "recall": tp / (tp + fn) if (tp + fn) > 0 else 0,
            "f1_score": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0,
            "support": cm[i, :].sum()
        }
    
    return {
        "confusion_matrix": cm,
        "per_class_metrics": per_class_metrics,
        "class_names": class_names
    }


def calculate_statistical_significance(
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    y_true: np.ndarray
) -> Dict[str, float]:
    """
    Calculate statistical significance between two models
    
    Args:
        y_pred_a: Predictions from model A
        y_pred_b: Predictions from model B
        y_true: True labels
    
    Returns:
        Dictionary with statistical test results
    """
    from scipy import stats
    
    # Accuracy comparison
    acc_a = accuracy_score(y_true, y_pred_a)
    acc_b = accuracy_score(y_true, y_pred_b)
    
    # McNemar's test
    n00 = np.sum((y_pred_a == y_true) & (y_pred_b == y_true))
    n01 = np.sum((y_pred_a == y_true) & (y_pred_b != y_true))
    n10 = np.sum((y_pred_a != y_true) & (y_pred_b == y_true))
    n11 = np.sum((y_pred_a != y_true) & (y_pred_b != y_true))
    
    mcnemar_stat = (abs(n01 - n10) - 1)**2 / (n01 + n10) if (n01 + n10) > 0 else 0
    mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, 1)
    
    return {
        "accuracy_a": float(acc_a),
        "accuracy_b": float(acc_b),
        "accuracy_difference": float(acc_a - acc_b),
        "mcnemar_statistic": float(mcnemar_stat),
        "mcnemar_p_value": float(mcnemar_p),
        "significant_at_0_05": mcnemar_p < 0.05
    }