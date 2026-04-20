"""
shap_analysis.py - SHAP Visualizations untuk Prediksi Triage
=============================================================
Modul ini menyediakan fungsi-fungsi untuk:
- SHAP Summary Plot (Bar & Beeswarm)
- SHAP Dependence Plot
- SHAP Waterfall Plot
- SHAP Force Plot
- SHAP Decision Plot
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import os


def compute_shap_values(model, X, feature_names=None):
    """
    Hitung SHAP values menggunakan TreeExplainer.

    Returns:
    --------
    explainer, shap_values
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)

    print(f"SHAP values computed for {X.shape[0]} samples, {X.shape[1]} features")
    return explainer, shap_values


def plot_summary_bar(shap_values, X, save_path=None, max_display=10):
    """
    SHAP Summary Plot (Bar) - Global feature importance.
    """
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X, plot_type="bar", max_display=max_display,
                      show=False, class_names=['Non-Urgent', 'Less Urgent', 'Urgent', 'Emergency'])
    plt.title('SHAP Feature Importance (Bar)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Summary bar plot saved to {save_path}")
    plt.show()


def plot_summary_beeswarm(shap_values, X, class_idx=None, save_path=None, max_display=10):
    """
    SHAP Summary Plot (Beeswarm) - Distribusi dampak fitur.

    Parameters:
    -----------
    class_idx : int or None
        Jika None, plot untuk semua kelas. Jika int, plot untuk kelas tertentu.
    """
    if class_idx is not None:
        class_names = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values[:, :, class_idx], X, max_display=max_display, show=False)
        plt.title(f'SHAP Beeswarm - {class_names[class_idx]}', fontsize=14, fontweight='bold')
    else:
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X, max_display=max_display, show=False)
        plt.title('SHAP Beeswarm - All Classes', fontsize=14, fontweight='bold')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Beeswarm plot saved to {save_path}")
    plt.show()


def plot_dependence(shap_values, X, feature, interaction_feature="auto",
                    class_idx=0, save_path=None):
    """
    SHAP Dependence Plot - Interaksi antar fitur.
    """
    plt.figure(figsize=(10, 6))
    class_names = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']
    shap.dependence_plot(feature, shap_values[:, :, class_idx].values, X,
                         interaction_index=interaction_feature, show=False)
    plt.title(f'SHAP Dependence: {feature} ({class_names[class_idx]})',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Dependence plot saved to {save_path}")
    plt.show()


def plot_waterfall(shap_values, index=0, class_idx=0, save_path=None, max_display=10):
    """
    SHAP Waterfall Plot - Penjelasan prediksi individual.
    """
    class_names = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']
    plt.figure(figsize=(12, 8))
    shap.waterfall_plot(shap_values[index, :, class_idx], max_display=max_display, show=False)
    plt.title(f'SHAP Waterfall - Sample {index} ({class_names[class_idx]})',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Waterfall plot saved to {save_path}")
    plt.show()


def plot_force(explainer, shap_values, X, index=0, class_idx=0, save_path=None):
    """
    SHAP Force Plot - Visualisasi kontribusi fitur untuk satu prediksi.
    """
    class_names = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']
    print(f"\nForce Plot - Sample {index} ({class_names[class_idx]}):")
    shap.force_plot(
        explainer.expected_value[class_idx],
        shap_values[index, :, class_idx].values,
        X.iloc[index] if hasattr(X, 'iloc') else X[index],
        matplotlib=True,
        show=False
    )
    plt.title(f'SHAP Force Plot - Sample {index}', fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Force plot saved to {save_path}")
    plt.show()


def plot_decision(explainer, shap_values, X, indices=None, class_idx=0, save_path=None):
    """
    SHAP Decision Plot - Alur keputusan model.
    """
    class_names = ['Non-Urgent (0)', 'Less Urgent (1)', 'Urgent (2)', 'Emergency (3)']
    if indices is None:
        indices = list(range(min(20, len(X))))

    plt.figure(figsize=(12, 10))
    shap.decision_plot(
        explainer.expected_value[class_idx],
        shap_values[indices, :, class_idx].values,
        X.iloc[indices] if hasattr(X, 'iloc') else X[indices],
        show=False
    )
    plt.title(f'SHAP Decision Plot ({class_names[class_idx]})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Decision plot saved to {save_path}")
    plt.show()


def generate_all_shap_plots(model, X_test, output_dir="outputs/figures"):
    """
    Generate semua plot SHAP dan simpan ke output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Computing SHAP values...")
    explainer, shap_values = compute_shap_values(model, X_test)

    print("\n1. Summary Bar Plot...")
    plot_summary_bar(shap_values, X_test,
                     save_path=os.path.join(output_dir, "shap_summary_bar.png"))

    print("\n2. Beeswarm Plots per class...")
    for class_idx in range(4):
        class_names = ['nonurgent', 'lessurgent', 'urgent', 'emergency']
        plot_summary_beeswarm(shap_values, X_test, class_idx=class_idx,
                              save_path=os.path.join(output_dir, f"shap_beeswarm_{class_names[class_idx]}.png"))

    print("\n3. Dependence Plots...")
    top_features = ['pain_level', 'body_temperature', 'oxygen_saturation', 'heart_rate']
    for feat in top_features:
        if feat in (X_test.columns if hasattr(X_test, 'columns') else []):
            plot_dependence(shap_values, X_test, feat,
                            save_path=os.path.join(output_dir, f"shap_dependence_{feat}.png"))

    print("\n4. Waterfall Plot (sample 0)...")
    plot_waterfall(shap_values, index=0,
                   save_path=os.path.join(output_dir, "shap_waterfall_sample0.png"))

    print("\n5. Force Plot (sample 0)...")
    plot_force(explainer, shap_values, X_test, index=0,
               save_path=os.path.join(output_dir, "shap_force_sample0.png"))

    print("\n6. Decision Plot...")
    plot_decision(explainer, shap_values, X_test,
                  save_path=os.path.join(output_dir, "shap_decision.png"))

    print(f"\nAll SHAP plots saved to {output_dir}/")
    return explainer, shap_values
