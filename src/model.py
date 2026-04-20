"""
model.py - Model Training Functions untuk Prediksi Triage
=========================================================
Modul ini menyediakan fungsi-fungsi untuk:
- Baseline models (Logistic Regression, Random Forest)
- XGBoost classifier
- Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
- Cross-validation
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')


def train_baseline_models(X_train, y_train, X_test, y_test):
    """
    Latih model baseline untuk perbandingan.

    Returns:
    --------
    dict berisi model dan skor
    """
    baselines = {}

    # Logistic Regression
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_train_score = lr.score(X_train, y_train)
    lr_test_score = lr.score(X_test, y_test)
    baselines['Logistic Regression'] = {
        'model': lr,
        'train_accuracy': lr_train_score,
        'test_accuracy': lr_test_score
    }
    print(f"  Train Accuracy: {lr_train_score:.4f}")
    print(f"  Test Accuracy: {lr_test_score:.4f}")

    # Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_train_score = rf.score(X_train, y_train)
    rf_test_score = rf.score(X_test, y_test)
    baselines['Random Forest'] = {
        'model': rf,
        'train_accuracy': rf_train_score,
        'test_accuracy': rf_test_score
    }
    print(f"  Train Accuracy: {rf_train_score:.4f}")
    print(f"  Test Accuracy: {rf_test_score:.4f}")

    return baselines


def train_xgboost_default(X_train, y_train, X_test, y_test):
    """
    Latih XGBoost dengan parameter default.

    Returns:
    --------
    model, train_accuracy, test_accuracy
    """
    print("Training XGBoost (default parameters)...")
    model = XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"  Train Accuracy: {train_acc:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")

    return model, train_acc, test_acc


def hyperparameter_tuning(X_train, y_train, method: str = "randomized",
                           n_iter: int = 50, cv: int = 5, random_state: int = 42):
    """
    Hyperparameter tuning untuk XGBoost.

    Parameters:
    -----------
    method : str
        'grid' untuk GridSearchCV (lambat, exhaustive)
        'randomized' untuk RandomizedSearchCV (cepat, sampling)

    Returns:
    --------
    best_model, best_params, cv_results
    """
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0],
        'min_child_weight': [1, 3, 5],
        'gamma': [0, 0.1],
        'reg_alpha': [0, 0.01],
        'reg_lambda': [1, 1.5],
    }

    base_model = XGBClassifier(
        objective='multi:softprob',
        eval_metric='mlogloss',
        random_state=random_state,
        n_jobs=-1
    )

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    if method == "randomized":
        print(f"RandomizedSearchCV with {n_iter} iterations, {cv}-fold CV...")
        search = RandomizedSearchCV(
            base_model, param_grid,
            n_iter=n_iter,
            cv=skf,
            scoring='f1_macro',
            random_state=random_state,
            n_jobs=-1,
            verbose=1
        )
    elif method == "grid":
        # Reduced grid for feasibility
        reduced_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.05, 0.1, 0.2],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9],
            'min_child_weight': [1, 3],
        }
        print(f"GridSearchCV with {cv}-fold CV...")
        search = GridSearchCV(
            base_model, reduced_grid,
            cv=skf,
            scoring='f1_macro',
            n_jobs=-1,
            verbose=1
        )
    else:
        raise ValueError(f"Method '{method}' tidak dikenal.")

    search.fit(X_train, y_train)

    print(f"\nBest F1-Score (CV): {search.best_score_:.4f}")
    print(f"Best Parameters: {search.best_params_}")

    return search.best_estimator_, search.best_params_, search.cv_results_


def cross_validate_model(model, X, y, cv: int = 5, random_state: int = 42):
    """
    Evaluasi model dengan Stratified K-Fold Cross-Validation.

    Returns:
    --------
    dict berisi scores per fold dan statistik
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    scoring_metrics = ['accuracy', 'f1_macro', 'f1_weighted']
    results = {}

    for metric in scoring_metrics:
        scores = cross_val_score(model, X, y, cv=skf, scoring=metric, n_jobs=-1)
        results[metric] = {
            'scores': scores,
            'mean': scores.mean(),
            'std': scores.std(),
        }
        print(f"{metric}: {scores.mean():.4f} (+/- {scores.std():.4f})")

    return results
