from transformers import AutoModelForSequenceClassification

from src.config import MODEL_NAME, NUM_LABELS, DEVICE

def initialize_model():
    """
    Initialize the pretrained model for multi-label classification.
    """

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        problem_type="multi_label_classification"
    )

    model = model.to(DEVICE)

    print("Model successfully initialized.")
    print(f"Model name : {MODEL_NAME}")
    print(f"Number of labels : {NUM_LABELS}")
    print(f"Device : {DEVICE}")

    return model