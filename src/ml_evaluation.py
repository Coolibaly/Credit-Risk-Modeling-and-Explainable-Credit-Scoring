import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import warnings

warnings.filterwarnings('ignore')
 
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                       cross_val_score, GridSearchCV)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier,
                                       GradientBoostingClassifier)
from sklearn.metrics import (roc_auc_score, roc_curve, auc,
                                       confusion_matrix, classification_report,
                                       f1_score, precision_score, recall_score,
                                       brier_score_loss, log_loss,
                                       precision_recall_curve)
from sklearn.utils.class_weight import compute_class_weight
from scipy.stats import ks_2samp




def ks_statistic(y_true, y_prob):
    """
    Kolmogorov-Smirnov stat = maximum difference between the cumulative distributions of good (y=0) and bad (y=1) payers.
    The higher the KS, the better the model separates the two populations.
    Benchmark: KS < 20 = low | 20-40 = OK | >40 = good
    
    """
    pos_scores = y_prob[y_true == 1]  # defect scores
    neg_scores = y_prob[y_true == 0]  # scores of non-defects
    ks_val, _ = ks_2samp(pos_scores, neg_scores)
    return ks_val
 
def evaluate_model(model, X_train, y_train, X_test, y_test, name, threshold=0.5):
    """
    Trains and evaluates a model. Returns a dict of metrics.
    """
    # Training
    model.fit(X_train, y_train)
 
    # Default probabilities (index column 1)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
 
    # ── Metric ──────────────────────────────────────────────
    auc_score = roc_auc_score(y_test, y_prob)
    ks_val    = ks_statistic(y_test, y_prob)
    gini_val  = 2 * auc_score - 1    # Gini = 2×AUC − 1 (bank standard)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    brier     = brier_score_loss(y_test, y_prob)
    ll        = log_loss(y_test, y_prob)
    cm        = confusion_matrix(y_test, y_pred)
 
    # ── Cross-validation AUC (more reliable for small datasets) ─
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
 
    # For CV, we only use training data
    cv_auc_scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring='roc_auc'
    )
 
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  AUC-ROC (test) : {auc_score:.4f}  |  Gini : {gini_val:.4f}")
    print(f"  KS Statistic   : {ks_val:.4f}")
    print(f"  F1-Score       : {f1:.4f}  |  Recall : {recall:.4f}  |  Precision : {precision:.4f}")
    print(f"  Brier Score    : {brier:.4f}  (< 0.1 = good, > 0.2 = bad)")
    print(f"  CV AUC         : {cv_auc_scores.mean():.4f} ± {cv_auc_scores.std():.4f}")
    print(f"  Folds AUC      : {[round(s,3) for s in cv_auc_scores]}")
    print(f"  Confusion Matrice (threshold={threshold}) :")
    print(f"    VN={cm[0,0]} FP={cm[0,1]} | FN={cm[1,0]} VP={cm[1,1]}")
 
    return {
        'name'        : name,
        'auc'         : auc_score,
        'ks'          : ks_val,
        'gini'        : gini_val,
        'f1'          : f1,
        'precision'   : precision,
        'recall'      : recall,
        'brier'       : brier,
        'logloss'     : ll,
        'cv_auc_mean' : cv_auc_scores.mean(),
        'cv_auc_std'  : cv_auc_scores.std(),
        'cv_auc_folds': cv_auc_scores.tolist(),
        'confusion_matrix': cm,
        'y_prob'      : y_prob,
        'y_pred'      : y_pred,
    }
 