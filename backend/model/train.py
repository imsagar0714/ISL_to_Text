import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from backend.model.dataset import SyntheticISLDataset
from backend.model.network import CNNLSTMClassifier
from backend.model.vocabulary import get_default_labels
from backend.utils.config import get_settings


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ISL CNN-LSTM model on synthetic data.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-per-class", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)

            total_loss += loss.item() * inputs.size(0)
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_examples += inputs.size(0)

    average_loss = total_loss / max(total_examples, 1)
    accuracy = total_correct / max(total_examples, 1)
    return average_loss, accuracy


def main() -> None:
    args = parse_args()
    settings = get_settings()
    set_seed(args.seed)

    labels = get_default_labels()
    dataset = SyntheticISLDataset(
        labels=labels,
        sequence_length=settings.sequence_length,
        feature_dim=settings.feature_dim,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )

    validation_size = max(len(labels), int(len(dataset) * 0.2))
    train_size = len(dataset) - validation_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNLSTMClassifier(num_classes=len(labels), grid_size=settings.grid_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    print(f"Training on {device} with {len(labels)} classes and {len(dataset)} synthetic sequences")

    best_state = None
    best_val_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_examples += inputs.size(0)

        train_loss = total_loss / max(total_examples, 1)
        train_accuracy = total_correct / max(total_examples, 1)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f}"
        )

        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {
                "state_dict": model.state_dict(),
                "labels": labels,
                "sequence_length": settings.sequence_length,
                "feature_dim": settings.feature_dim,
                "grid_size": settings.grid_size,
            }

    if best_state is None:
        best_state = {
            "state_dict": model.state_dict(),
            "labels": labels,
            "sequence_length": settings.sequence_length,
            "feature_dim": settings.feature_dim,
            "grid_size": settings.grid_size,
        }

    settings.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, settings.model_path)

    with Path(settings.labels_path).open("w", encoding="utf-8") as handle:
        json.dump(labels, handle, indent=2)

    print(f"Saved checkpoint to {settings.model_path}")
    print(f"Saved labels to {settings.labels_path}")


if __name__ == "__main__":
    main()
