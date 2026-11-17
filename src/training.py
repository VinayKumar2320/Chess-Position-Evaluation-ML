import time
import copy
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

def get_device() -> torch.device:
    """Detects Apple Silicon MPS, CUDA, or CPU fallback."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

class ChessDataset(Dataset):
    """PyTorch Dataset for (N, C, 8, 8) tensors and continuous targets."""
    def __init__(self, tensors, targets):
        if not isinstance(tensors, torch.Tensor):
            self.tensors = torch.from_numpy(tensors).float()
        else:
            self.tensors = tensors.float()
        if not isinstance(targets, torch.Tensor):
            self.targets = torch.from_numpy(targets).float()
        else:
            self.targets = targets.float()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.tensors[idx], self.targets[idx]

def get_seeded_loader(dataset: Dataset, batch_size=64, shuffle=True, seed=42) -> DataLoader:
    """Creates a DataLoader with deterministic shuffling via PyTorch generator."""
    if shuffle:
        gen = torch.Generator()
        gen.manual_seed(seed)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=gen)
    else:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

def train_neural_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                       epochs=45, lr=1e-3, weight_decay=1e-4, patience=12,
                       device=None, verbose=True, model_name="Model"):
    """
    Standardized training loop with MSE loss, Adam optimizer,
    learning rate decay, and validation-loss early stopping.
    Restores the best model state before returning.
    """
    if device is None:
        device = get_device()

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_mae": []
    }

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()

    if verbose:
        print(f"Training {model_name} on {device} (Max Epochs={epochs}, Patience={patience})...")

    for epoch in range(1, epochs + 1):
        # 1. Training Phase
        model.train()
        train_loss_acc = 0.0
        train_samples = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()

            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            train_loss_acc += loss.item() * len(batch_y)
            train_samples += len(batch_y)

        train_loss = train_loss_acc / train_samples

        # 2. Validation Phase
        model.eval()
        val_loss_acc = 0.0
        val_mae_acc = 0.0
        val_samples = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x)
                loss = criterion(preds, batch_y)

                val_loss_acc += loss.item() * len(batch_y)
                val_mae_acc += torch.abs(preds - batch_y).sum().item()
                val_samples += len(batch_y)

        val_loss = val_loss_acc / val_samples
        val_mae = val_mae_acc / val_samples
        scheduler.step(val_loss)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_mae"].append(val_mae)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (epoch % 5 == 0 or epoch == 1 or patience_counter == 0):
            flag = "*" if patience_counter == 0 else ""
            print(f"  Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | Val MAE: {val_mae:.4f} {flag}")

        if patience_counter >= patience:
            if verbose:
                print(f"  Early stopping triggered at Epoch {epoch}! Best Epoch {best_epoch} (Val Loss: {best_val_loss:.5f})")
            break

    elapsed = time.time() - start_time
    if best_weights is not None:
        model.load_state_dict(best_weights)

    return history, elapsed, best_epoch

def predict_model(model: nn.Module, X: np.ndarray, device=None, batch_size=256) -> np.ndarray:
    """Runs inference and returns 1D numpy predictions."""
    if device is None:
        device = get_device()
    model.eval()
    model = model.to(device)
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[i:i+batch_size]).float().to(device)
            p = model(batch).cpu().numpy().reshape(-1)
            preds.append(p)
    return np.concatenate(preds)
