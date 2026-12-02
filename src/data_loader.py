import os
import pandas as pd

from src.config import (
    TRAIN_DATA_PATH,
    VALIDATION_DATA_PATH,
    TEST_DATA_PATH,
    TEXT_COLUMN,
    LABEL_COLUMNS
)

# DATA SCHEMA VALIDATION
def validate_dataframe(df, dataset_name):
    """
    Memvalidasi struktur dasar dataset.

    Pemeriksaan:
    - Kolom teks tersedia.
    - Enam kolom label tersedia.
    - Tidak ada missing value pada kolom yang digunakan.
    - Kolom teks berisi string.
    - Nilai label hanya 0 dan 1.
    """

    required_columns = [
        TEXT_COLUMN
    ] + LABEL_COLUMNS

    # periksa kolom
    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{dataset_name}: Kolom tidak ditemukan: "
            f"{missing_columns}"
        )

    # periksa missing values
    if df[required_columns].isnull().any().any():
        raise ValueError(
            f"{dataset_name}: Terdapat missing values"
        )

    # periksa tipe data teks
    if not df[TEXT_COLUMN].apply(
        lambda x: isinstance(x, str)
    ).all():
        raise ValueError(
            f"{dataset_name}: Terdapat data teks non-string"
        )

    # periksa empty text
    empty_text = df[TEXT_COLUMN].str.strip().eq("")

    if empty_text.any():
        raise ValueError(
            f"{dataset_name}: Terdapat empty text"
        )

    # periksa nilai label
    for label in LABEL_COLUMNS:
        unique_values = set(
            df[label].unique()
        )

        if not unique_values.issubset({0, 1}):
            raise ValueError(
                f"{dataset_name}: Label '{label}'"
                f"memiliki nilai tidak valid: {unique_values}"
            )

    print(f"{dataset_name}: Schema validation berhasil")

# LOAD DATASET SPLITS
def load_data_splits():
    """
    Memuat training, validation, dan testing dataset.

    Returns:
        train_df
        val_df
        test_df
    """

    dataset_paths = {
        "Training": TRAIN_DATA_PATH,
        "Validation": VALIDATION_DATA_PATH,
        "Testing": TEST_DATA_PATH
    }

    dataframes = {}

    # periksa keberadaan file
    for dataset_name, file_path in dataset_paths.items():
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"File {dataset_name} tidak ditemukan"
                f"{file_path}"
            )

        dataframes[dataset_name] = pd.read_csv(file_path)

    train_df = dataframes["Training"]
    val_df = dataframes["Validation"]
    test_df = dataframes["Testing"]

    # validasi setiap dataset
    validate_dataframe(train_df, "Training Dataset")
    validate_dataframe(val_df, "Validation Dataset")
    validate_dataframe(test_df, "Testing Dataset")

    # informasi dataset
    print("\n========== DATASET INFORMATION ==========")
    print("Training Dataset:", train_df.shape)
    print("Validation Dataset:", val_df.shape)
    print("Testing Dataset:", test_df.shape)

    print("\nDataset loading completed.")

    return train_df, val_df, test_df