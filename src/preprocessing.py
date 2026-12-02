import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from src.config import (
    MODEL_NAME,
    MAX_LENGTH,
    BATCH_SIZE,
    TEXT_COLUMN,
    LABEL_COLUMNS
)

# LOAD TOKENIZER
def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Tokenizer loaded successfully.")
    print("Model:", MODEL_NAME)
    print("Vocabulary size:", tokenizer.vocab_size)
    print("Maximum model position:", tokenizer.model_max_length)

    return tokenizer

# CUSTOM DATASET
class ToxicCommentDataset(Dataset):
    """
    Custom PyTorch Dataset untuk
    Multi-Label Toxic Comment Classification.
    """

    def __init__(self, dataframe, tokenizer, label_columns=LABEL_COLUMNS, max_length=MAX_LENGTH):
        self.texts = dataframe[TEXT_COLUMN].tolist()
        self.labels = dataframe[label_columns].values
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        labels = self.labels[idx]

        # tokenization
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding ["input_ids"].squeeze(0),
            "attention_mask": encoding ["attention_mask"].squeeze(0),
            "labels": torch.tensor(labels, dtype=torch.float32)
        }

# CREATE DATASET
def create_datasets(train_df, val_df, test_df, tokenizer):
    train_dataset = ToxicCommentDataset(train_df, tokenizer)
    val_dataset = ToxicCommentDataset(val_df, tokenizer)
    test_dataset = ToxicCommentDataset(test_df, tokenizer)

    print("\n========== DATASET INFORMATION ==========")
    print("Training dataset:", len(train_dataset))
    print("Validation dataset:", len(val_dataset))
    print("Testing dataset:", len(test_dataset))

    return train_dataset, val_dataset, test_dataset

# CREATE DATALOADERS
def create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size=BATCH_SIZE):
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print("\n========== DATALOADER INFORMATION ==========")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    return train_loader, val_loader, test_loader

# PREPARE DATA PIPELINE
def prepare_data_pipeline(train_df, val_df, test_df, batch_size=BATCH_SIZE):
    """
    Menjalankan keseluruhan preprocessing pipeline.

    Returns:
        tokenizer
        train_dataset
        val_dataset
        test_dataset
        train_loader
        val_loader
        test_loader
    """

    # load tokenizer
    tokenizer = load_tokenizer()

    # create datasets
    (train_dataset, val_dataset, test_dataset) = create_datasets(train_df, val_df, test_df, tokenizer)

    # create dataloaders
    (train_loader, val_loader, test_loader) = create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size)

    return (tokenizer, train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader)