
import torch

from src.config import (
    DEVICE,
    MAX_LENGTH,
    THRESHOLD,
    LABEL_COLUMNS
)

from src.preprocessing import load_tokenizer
from src.evaluation import initialize_and_load_model


def load_inference_model(checkpoint_path=None):
    """
    Load tokenizer and trained model for inference.
    """

    tokenizer = load_tokenizer()

    if checkpoint_path is None:
        model = initialize_and_load_model()
    else:
        model = initialize_and_load_model(checkpoint_path)

    model.eval()

    print("Inference model successfully loaded.")

    return tokenizer, model


def predict_single(text, tokenizer, model, threshold=THRESHOLD):
    """
    Predict toxicity labels for a single comment.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must be a non-empty string.")

    # Tokenization
    encoding = tokenizer(
        text,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    # Model prediction
    model.eval()

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits
        probabilities = torch.sigmoid(logits)

    probabilities = probabilities.squeeze(0).cpu().numpy()

    # Apply threshold
    predictions = (probabilities >= threshold).astype(int)

    results = {
        "text": text,
        "probabilities": {
            label: float(probability)
            for label, probability in zip(
                LABEL_COLUMNS,
                probabilities
            )
        },
        "predictions": {
            label: int(prediction)
            for label, prediction in zip(
                LABEL_COLUMNS,
                predictions
            )
        },
        "predicted_labels": [
            label
            for label, prediction in zip(
                LABEL_COLUMNS,
                predictions
            )
            if prediction == 1
        ]
    }

    return results


def predict_batch(texts, tokenizer, model, threshold=THRESHOLD):
    """
    Predict toxicity labels for multiple comments.
    """

    if not isinstance(texts, (list, tuple)) or len(texts) == 0:
        raise ValueError("Texts must be a non-empty list or tuple.")

    results = []

    for text in texts:
        result = predict_single(
            text,
            tokenizer,
            model,
            threshold
        )

        results.append(result)

    return results


def display_predictions(results):
    """
    Display inference results.
    """

    for index, result in enumerate(results, start=1):

        print(f"\nComment {index}")
        print("=" * 60)

        print("Text:")
        print(result["text"])

        print("\nPredicted Labels:")

        if result["predicted_labels"]:
            for label in result["predicted_labels"]:
                print(f"- {label}")
        else:
            print("No toxic labels detected.")

        print("\nLabel Probabilities:")

        for label, probability in result["probabilities"].items():
            print(f"{label}: {probability:.4f}")
