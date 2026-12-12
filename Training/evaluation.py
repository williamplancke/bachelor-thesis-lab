"""Validation on already encoded CUDA inputs; never fit a tokenizer here."""
import torch

from Training.device import require_cuda
from Training.metrics import classification_metrics, confusion_matrix


def evaluate_dataset(model, dataset, labels):
    """Return mean loss and classification metrics, restoring the model's mode."""
    device = require_cuda(next(model.parameters()).device)
    was_training = model.training
    total_loss = 0.0
    targets, predictions = [], []
    model.eval()
    try:
        with torch.no_grad():
            for input_ids, attention_mask, target in dataset:
                if any(tensor.device != device for tensor in (input_ids, attention_mask, target)):
                    raise ValueError("Validation inputs and model must be on the same CUDA device.")
                logits = model(input_ids.unsqueeze(0), attention_mask.unsqueeze(0))
                total_loss += torch.nn.functional.cross_entropy(logits, target.unsqueeze(0)).item()
                targets.append(target.item())
                predictions.append(logits.argmax(dim=1).item())
    finally:
        model.train(was_training)
    matrix = confusion_matrix(targets, predictions, len(labels))
    metrics = classification_metrics(matrix)
    return {
        "labels": labels, "loss": total_loss / len(targets),
        "confusion_matrix": matrix.tolist(), "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class": {label: metrics["per_class"][index] for index, label in enumerate(labels)},
    }
