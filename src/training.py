import copy

import torch


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    count = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    if count == 0:
        raise ValueError("Cannot run an epoch with an empty data loader")
    return total_loss / count, correct / count


def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs):
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_state = None
    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
        print(
            f"Epoch {epoch + 1:02d}/{epochs}: "
            f"train loss={train_loss:.4f}, train acc={train_acc:.2%}, "
            f"val loss={val_loss:.4f}, val acc={val_acc:.2%}"
        )
    model.load_state_dict(best_state)
    history["best_epoch"] = int(max(range(epochs), key=history["val_acc"].__getitem__))
    return history
