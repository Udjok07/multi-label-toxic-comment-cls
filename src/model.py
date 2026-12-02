import torch
import torch.nn as nn
from transformers import AutoModel

from src.config import MODEL_NAME, NUM_LABELS

class ToxicCommentClassifier(nn.Module):
    """
    DistilRoBERTa-based model for multi-label toxic comment classification.
    """

    def __init__(self, model_name=MODEL_NAME, num_labels=NUM_LABELS):
        super(ToxicCommentClassifier, self).__init__()

        # load pretrained DistilRoBERTa
        self.encoder = AutoModel.from_pretrained(model_name)

        # classification layer
        self.classifier = nn.Linear(
            self.encoder.config.hidden_size,
            num_labels
        )

    def forward(self, input_ids, attention_mask):
        # extraxt contextual representation
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        ) 

        # use representation of the first token ([CLS])
        pooled_output = outputs.last_hidden_state[:, 0, :]

        # generate logits for all labels
        logits = self.classifier(pooled_output)

        return logits

def initialize_model():
    """
    Initialize the classifier and move it to the configured device.
    """

    from src.config import DEVICE

    model = ToxicCommentClassifier()
    model = model.to(DEVICE)

    print("Model successfully initialized.")
    print(f"Model name : {MODEL_NAME}")
    print(f"Number of labels : {NUM_LABELS}")
    print(f"Device : {DEVICE}")

    return model