import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from src.config import (
    DEVICE,
    LEARNING_RATE,
    EPOCHS,
    WEIGHT_DECAY,
    CHECKPOINT_DIR
)

from src.model import initialize_model

def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(train_loader, desc="Training")

    for batch in progress_bar:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        # reset gradiens
        optimizer.zero_grad()

        # forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        logits = outputs.logits

        # calculate loss
        loss = criterion(logits, labels)

        # backpropagation
        loss.backward()

        # update model parameters
        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(loss=loss.item())

    average_loss = total_loss / len(train_loader)
    return average_loss

def validate_one_epoch(model, val_loader, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validation")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            # forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            logits = outputs.logits

            # calculate validation loss
            loss = criterion(logits, labels)

            total_loss += loss.item()

            progress_bar.set_postfix(loss=loss.item())

    average_loss = total_loss / len(val_loader)
    return average_loss

def train_model(model, train_loader, val_loader, epochs=EPOCHS, learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, checkpoint_dir=CHECKPOINT_DIR):
    """
    Train the model and save checkpoint after each epoch.
    """

    os.makedirs(checkpoint_dir, exist_ok=True)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    training_history = []

    print("\nStarting model training...")
    print(f"Device: {DEVICE}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Weight decay: {weight_decay}")

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        # training
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        # validation
        val_loss = validate_one_epoch(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

        training_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        # save checkpoint
        checkpoint_path = os.path.join(
            checkpoint_dir,
            f"checkpoint_epoch_{epoch}.pt"
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss
            },
            checkpoint_path
        )

        print(f"Checkpoint saved: {checkpoint_path}")

    print("\nTraining completed!")

    return model, training_history

if __name__ == "__main__":
    print("This module should be executed through the main project pipeline.")