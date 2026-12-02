import os
import torch
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    classification_report
)

from src.config import (
    DEVICE,
    THRESHOLD,
    LABEL_COLUMNS,
    FINAL_CHECKPOINT_PATH
)

from src.model import initialize_model

def load_checkpoint(model, checkpoint_path=FINAL_CHECKPOINT_PATH):
    """
    Load trained model weights from a checkpoint.
    """

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    print(f"Checkpoint loaded: {checkpoint_path}")

    if "epoch" in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")

    return model

def predict_model(model, data_loader):
    """
    Generate probabilities and ground-truth labels.
    """

    model.eval()

    all_probabilities = []
    all_labels = []

    with torch.no_grad():

        for batch in data_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits
            
            probabilities = torch.sigmoid(logits)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            all_labels.append(
                labels.numpy()
            )

    all_probabilities = np.vstack(all_probabilities)
    all_labels = np.vstack(all_labels)

    return all_probabilities, all_labels

def calculate_metrics(y_true, y_probabilities, threshold=THRESHOLD):
    """
    Calculate multi-label classification metrics.
    """

    y_pred = (y_probabilities >= threshold).astype(int)

    metrics = {
        "micro_precision": precision_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "micro_recall": recall_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "micro_f1": f1_score(
            y_true, y_pred, average="micro", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "hamming_loss": hamming_loss(y_true, y_pred)
    }

    return metrics, y_pred

def evaluate_model(model, data_loader, threshold=THRESHOLD, dataset_name="Evaluation"):
    """
    Evaluate the model and display classification metrics.
    """

    y_probabilities, y_true = predict_model(
        model,
        data_loader
    )

    metrics, y_pred = calculate_metrics(
        y_true,
        y_probabilities,
        threshold
    )

    print(f"\n{dataset_name} Results")
    print("=" * 60)

    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=LABEL_COLUMNS,
            zero_division=0
        )
    )

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probabilities": y_probabilities
    }

def initialize_and_load_model(checkpoint_path=FINAL_CHECKPOINT_PATH):
    """
    Initialize the architecture and load trained weights.
    """

    model = initialize_model()

    model = load_checkpoint(
        model,
        checkpoint_path
    )

    return model