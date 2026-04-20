"""
preprocessing.py - Pipeline Preprocessing untuk Prediksi Triage
===============================================================
Modul ini menyediakan fungsi-fungsi untuk:
- Load dan verifikasi data
- Encoding fitur kategorikal
- Feature scaling
- Penanganan class imbalance (SMOTE)
- Split data (stratified)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek


def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset dari file CSV."""
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]} baris, {df.shape[1]} kolom")
    return df


def verify_data_quality(df: pd.DataFrame) -> dict:
    """
    Verifikasi kualitas data:
    - Missing values
    - Duplikasi
    - Konsistensi range
    """
    report = {
        "shape": df.shape,
        "missing_values": df.isnull().sum().to_dict(),
        "total_missing": df.isnull().sum().sum(),
        "duplicates": df.duplicated().sum(),
        "dtypes": df.dtypes.to_dict(),
    }

    # Range check untuk fitur numerik
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    range_info = {}
    for col in numeric_cols:
        range_info[col] = {"min": df[col].min(), "max": df[col].max(), "mean": df[col].mean(), "std": df[col].std()}
    report["range_info"] = range_info

    return report


def encode_arrival_mode(df: pd.DataFrame, method: str = "label") -> pd.DataFrame:
    """
    Encoding fitur kategorikal 'arrival_mode'.

    Parameters:
    -----------
    df : DataFrame
        DataFrame input
    method : str
        'label' untuk Label Encoding (ordinal: walk_in=0, wheelchair=1, ambulance=2)
        'onehot' untuk One-Hot Encoding

    Returns:
    --------
    DataFrame dengan 'arrival_mode' ter-encode
    """
    df_encoded = df.copy()

    if method == "label":
        # Ordinal encoding berdasarkan urgensi: walk_in < wheelchair < ambulance
        ordinal_map = {"walk_in": 0, "wheelchair": 1, "ambulance": 2}
        df_encoded["arrival_mode"] = df_encoded["arrival_mode"].map(ordinal_map)
        print("Label Encoding diterapkan: walk_in=0, wheelchair=1, ambulance=2")
    elif method == "onehot":
        dummies = pd.get_dummies(df_encoded["arrival_mode"], prefix="arrival", dtype=int)
        df_encoded = pd.concat([df_encoded.drop("arrival_mode", axis=1), dummies], axis=1)
        print(f"One-Hot Encoding diterapkan: {list(dummies.columns)}")
    else:
        raise ValueError(f"Method '{method}' tidak dikenal. Gunakan 'label' atau 'onehot'.")

    return df_encoded


def split_data(df: pd.DataFrame, target_col: str = "triage_level",
               test_size: float = 0.2, random_state: int = 42):
    """
    Split data menjadi training dan testing set dengan stratified sampling.

    Returns:
    --------
    X_train, X_test, y_train, y_test
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Training set: {X_train.shape[0]} sampel")
    print(f"Testing set: {X_test.shape[0]} sampel")
    print(f"Distribusi target (train): {y_train.value_counts().sort_index().to_dict()}")
    print(f"Distribusi target (test): {y_test.value_counts().sort_index().to_dict()}")

    return X_train, X_test, y_train, y_test


def apply_scaling(X_train, X_test, method: str = "standard"):
    """
    Terapkan feature scaling.

    Parameters:
    -----------
    method : str
        'standard' untuk StandardScaler, 'minmax' untuk MinMaxScaler

    Returns:
    --------
    X_train_scaled, X_test_scaled, scaler
    """
    if method == "standard":
        scaler = StandardScaler()
    else:
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    print(f"{method.capitalize()}Scaler diterapkan pada {len(X_train.columns)} fitur")
    return X_train_scaled, X_test_scaled, scaler


def apply_smote(X_train, y_train, method: str = "smote", random_state: int = 42):
    """
    Terapkan SMOTE untuk menangani class imbalance.

    Parameters:
    -----------
    method : str
        'smote' untuk SMOTE standar
        'smotetomek' untuk SMOTE + Tomek Links

    Returns:
    --------
    X_resampled, y_resampled
    """
    print(f"\nDistribusi sebelum {method.upper()}:")
    print(y_train.value_counts().sort_index())

    if method == "smote":
        sampler = SMOTE(random_state=random_state)
    elif method == "smotetomek":
        sampler = SMOTETomek(random_state=random_state)
    else:
        raise ValueError(f"Method '{method}' tidak dikenal.")

    X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

    print(f"\nDistribusi setelah {method.upper()}:")
    print(pd.Series(y_resampled).value_counts().sort_index())
    print(f"\nTotal sampel: {len(X_resampled)} (dari {len(X_train)})")

    return X_resampled, y_resampled


def full_preprocessing_pipeline(filepath: str, encoding_method: str = "label",
                                 scaling: bool = False, balance_method: str = "smote",
                                 test_size: float = 0.2, random_state: int = 42):
    """
    Pipeline preprocessing lengkap.

    Returns:
    --------
    dict berisi semua data yang diproses
    """
    # 1. Load data
    df = load_data(filepath)

    # 2. Verify quality
    quality_report = verify_data_quality(df)

    # 3. Encode
    df_encoded = encode_arrival_mode(df, method=encoding_method)

    # 4. Split
    X_train, X_test, y_train, y_test = split_data(df_encoded, test_size=test_size, random_state=random_state)

    # 5. Scaling (opsional)
    scaler = None
    if scaling:
        X_train, X_test, scaler = apply_scaling(X_train, X_test)

    # 6. Balance
    X_train_balanced, y_train_balanced = apply_smote(X_train, y_train, method=balance_method, random_state=random_state)

    return {
        "df_original": df,
        "df_encoded": df_encoded,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_balanced": X_train_balanced,
        "y_train_balanced": y_train_balanced,
        "scaler": scaler,
        "quality_report": quality_report,
    }
