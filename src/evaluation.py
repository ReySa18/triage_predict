"""
evaluation.py - Metrik Evaluasi untuk Prediksi Triage
=====================================================
Modul ini menyediakan fungsi-fungsi untuk:
- Classification report
- Confusion matrix
- ROC-AUC (One-vs-Rest)
- Perbandingan model
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize
import os


def get_classification_report(y_true, y_pred, target_names=None):
    """
    Generate classification report lengkap.

    Returns:
    --------
    report_str, report_dict
    """
    if target_names is None:
        target_names = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']

    report_str = classification_report(y_true, y_pred, target_names=target_names)
    report_dict = classification_report(y_true, y_pred, target_names=target_names, output_dict=True)

    print("=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(report_str)

    return report_str, report_dict


def get_metrics_summary(y_true, y_pred, y_prob=None):
    """
    Ringkasan metrik evaluasi.

    Returns:
    --------
    dict berisi semua metrik
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro'),
        'recall_macro': recall_score(y_true, y_pred, average='macro'),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted'),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted'),
    }

    if y_prob is not None:
        try:
            metrics['roc_auc_ovr'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
            metrics['roc_auc_ovo'] = roc_auc_score(y_true, y_prob, multi_class='ovo', average='macro')
        except Exception as e:
            print(f"ROC-AUC calculation error: {e}")

    print("=" * 60)
    print("METRICS SUMMARY")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:25s}: {v:.4f}")

    return metrics


def plot_confusion_matrix(y_true, y_pred, save_path=None, figsize=(10, 8)):
    """
    Plot confusion matrix dengan heatmap.
    """
    labels = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']
    cm = confusion_matrix(y_true, y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(figsize[0] * 2, figsize[1]))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels,
                yticklabels=labels, ax=axes[0])
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Actual', fontsize=12)
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].tick_params(axis='y', rotation=0)

    # Normalized
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='YlOrRd', xticklabels=labels,
                yticklabels=labels, ax=axes[1])
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Actual', fontsize=12)
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    plt.show()

    return cm


def plot_roc_curves(y_true, y_prob, save_path=None, figsize=(10, 8)):
    """
    Plot ROC curves (One-vs-Rest) untuk setiap kelas.
    """
    classes = [0, 1, 2, 3]
    class_names = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']
    y_true_bin = label_binarize(y_true, classes=classes)

    fig, ax = plt.subplots(figsize=figsize)
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']

    for i, (cls, name, color) in enumerate(zip(classes, class_names, colors)):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves (One-vs-Rest)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curves saved to {save_path}")
    plt.show()


def compare_models(models_results: dict, save_path=None, figsize=(12, 6)):
    """
    Tabel dan chart perbandingan model.

    Parameters:
    -----------
    models_results : dict
        {'Model Name': {'accuracy': ..., 'f1_macro': ..., 'f1_weighted': ...}, ...}
    """
    df_compare = pd.DataFrame(models_results).T
    df_compare = df_compare.round(4)

    print("=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(df_compare.to_string())

    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    metrics_to_plot = [col for col in df_compare.columns if col in ['accuracy', 'f1_macro', 'f1_weighted']]
    df_compare[metrics_to_plot].plot(kind='bar', ax=ax, width=0.7)
    ax.set_title('Perbandingan Performa Model', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12)
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10)
    ax.tick_params(axis='x', rotation=0)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=8, padding=3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Model comparison saved to {save_path}")
    plt.show()

    return df_compare
