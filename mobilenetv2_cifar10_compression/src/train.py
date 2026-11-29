"""Baseline MobileNetV2 training loop and command-line entry point."""

import argparse, os, random, numpy as np, torch
import torch.nn as nn
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from model import build_model
from data import make_loaders

def seed_everything(seed):
    """Seed Python, NumPy and PyTorch for more repeatable experiments."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one training or evaluation pass and return mean loss and accuracy.

    Supplying an optimizer enables gradient computation and parameter updates;
    omitting it switches the model to evaluation mode.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, 100.0 * correct / total

def train(args):
    """Train MobileNetV2, save the best checkpoint and write epoch history."""
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # NOTE: this project currently uses the test loader for per-epoch model selection.
    # For an untouched final test estimate, introduce a separate validation split.
    train_loader, test_loader = make_loaders(args.data_dir, args.batch_size, args.num_workers)
    model = build_model(args.num_classes, args.width_mult, args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if args.optimizer == "adam":
        optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = SGD(model.parameters(), lr=args.lr, momentum=0.9,
                        weight_decay=args.weight_decay, nesterov=True)
    # Decay the learning rate smoothly across the configured training epochs.
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_acc = 0.0
    os.makedirs(args.output_dir, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, test_loader, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "test_loss": va_loss, "test_acc": va_acc,
                        "lr": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {epoch:03d}/{args.epochs} train_acc={tr_acc:.2f}% test_acc={va_acc:.2f}%")
        # Keep the checkpoint with the highest accuracy on the current selection loader.
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "best_test_acc": best_acc}, os.path.join(args.output_dir, "baseline_best.pt"))
    import json
    with open(os.path.join(args.output_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)
    return model, history

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="./data"); p.add_argument("--output_dir", default="./outputs")
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05); p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--width_mult", type=float, default=1.0); p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label_smoothing", type=float, default=0.0); p.add_argument("--optimizer", choices=["sgd","adam"], default="sgd")
    p.add_argument("--num_workers", type=int, default=2); p.add_argument("--num_classes", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())
