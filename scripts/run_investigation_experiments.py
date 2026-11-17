import os
import sys
import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Add root and deps to sys.path
sys.path.insert(0, ".")
sys.path.insert(0, "./deps")

import src

device = src.get_device()
print(f"=== Starting Investigation Experiments on {device} ===")

# Load data
df_eval = pd.read_csv("data/pilot_evaluations.csv")
tensors_npz = np.load("data/pilot_evaluations_tensors.npz", allow_pickle=True)
X_all_18 = tensors_npz["tensors"].astype(np.float32)
y_all = df_eval["deep_norm"].values.astype(np.float32)

train_mask = (df_eval["split"] == "train").values
val_mask = (df_eval["split"] == "val").values
test_mask = (df_eval["split"] == "test").values

X_train_18, y_train = X_all_18[train_mask], y_all[train_mask]
X_val_18, y_val = X_all_18[val_mask], y_all[val_mask]
X_test_18, y_test = X_all_18[test_mask], y_all[test_mask]

# Also create 12-channel tensors (channels 0-11)
X_train_12 = X_train_18[:, :12, :, :]
X_val_12 = X_val_18[:, :12, :, :]
X_test_12 = X_test_18[:, :12, :, :]

print(f"Dataset splits: Train={len(X_train_18)}, Val={len(X_val_18)}, Test={len(X_test_18)}")

# ==============================================================================
# 1. LEARNING CURVE EXPERIMENT (Fractions: 10%, 25%, 50%, 75%, 100%)
# ==============================================================================
SEEDS = [42, 123, 2026]
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]

lc_csv_path = "investigation_artifacts/learning_curve_metrics.csv"
lc_results = []

# If 100% data results already exist from repeated seeds, reuse or recalculate consistently
# Let's run all fractions deterministically
val_ds_18 = src.ChessDataset(X_val_18, y_val)
val_loader_18 = src.get_seeded_loader(val_ds_18, batch_size=64, shuffle=False)

print("\n--- Running Learning Curve Experiments ---")
for frac in FRACTIONS:
    sub_n = max(1, int(frac * len(X_train_18)))
    print(f"\n>> Fraction: {int(frac*100)}% ({sub_n} positions)")

    # Nested subset: first sub_n positions
    X_sub = X_train_18[:sub_n]
    y_sub = y_train[:sub_n]

    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        # 1. MLP
        train_ds = src.ChessDataset(X_sub, y_sub)
        train_loader = src.get_seeded_loader(train_ds, batch_size=64, shuffle=True, seed=seed)

        torch.manual_seed(seed)
        mlp = src.ChessMLP(in_channels=18).to(device)
        hist_mlp, el_mlp, ep_mlp = src.train_neural_model(
            mlp, train_loader, val_loader_18, epochs=45, lr=1e-3,
            weight_decay=1e-4, patience=12, device=device, verbose=False,
            model_name=f"MLP_frac{int(frac*100)}_s{seed}"
        )
        mlp_preds = src.predict_model(mlp, X_test_18, device=device)
        mlp_val_preds = src.predict_model(mlp, X_val_18, device=device)
        mlp_train_preds = src.predict_model(mlp, X_sub, device=device)

        m_test = src.compute_regression_metrics(y_test, mlp_preds)
        m_val = src.compute_regression_metrics(y_val, mlp_val_preds)
        m_train = src.compute_regression_metrics(y_sub, mlp_train_preds)

        lc_results.append({
            "model": "MLP",
            "fraction": frac,
            "train_size": sub_n,
            "seed": seed,
            "train_mae": m_train["MAE"],
            "val_mae": m_val["MAE"],
            "test_mae": m_test["MAE"],
            "test_rmse": m_test["RMSE"],
            "best_epoch": ep_mlp,
            "train_seconds": round(el_mlp, 2)
        })

        # 2. CNN
        torch.manual_seed(seed)
        cnn = src.ChessCNN(in_channels=18).to(device)
        hist_cnn, el_cnn, ep_cnn = src.train_neural_model(
            cnn, train_loader, val_loader_18, epochs=45, lr=1e-3,
            weight_decay=1e-4, patience=12, device=device, verbose=False,
            model_name=f"CNN_frac{int(frac*100)}_s{seed}"
        )
        cnn_preds = src.predict_model(cnn, X_test_18, device=device)
        cnn_val_preds = src.predict_model(cnn, X_val_18, device=device)
        cnn_train_preds = src.predict_model(cnn, X_sub, device=device)

        c_test = src.compute_regression_metrics(y_test, cnn_preds)
        c_val = src.compute_regression_metrics(y_val, cnn_val_preds)
        c_train = src.compute_regression_metrics(y_sub, cnn_train_preds)

        lc_results.append({
            "model": "CNN",
            "fraction": frac,
            "train_size": sub_n,
            "seed": seed,
            "train_mae": c_train["MAE"],
            "val_mae": c_val["MAE"],
            "test_mae": c_test["MAE"],
            "test_rmse": c_test["RMSE"],
            "best_epoch": ep_cnn,
            "train_seconds": round(el_cnn, 2)
        })

        print(f"  Seed {seed:4d} | MLP Test MAE: {m_test['MAE']:.4f} | CNN Test MAE: {c_test['MAE']:.4f}")

df_lc = pd.DataFrame(lc_results)
df_lc.to_csv(lc_csv_path, index=False)
print(f"\nSaved learning curve metrics to {lc_csv_path}")

# ==============================================================================
# 2. ABLATION 1: 18-CHANNEL VS 12-CHANNEL REPRESENTATION
# ==============================================================================
print("\n--- Running Ablation 1: 18-Channel vs. 12-Channel Representation ---")
val_ds_12 = src.ChessDataset(X_val_12, y_val)
val_loader_12 = src.get_seeded_loader(val_ds_12, batch_size=64, shuffle=False)

ablation_12_results = []
for seed in SEEDS:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_ds_12 = src.ChessDataset(X_train_12, y_train)
    train_loader_12 = src.get_seeded_loader(train_ds_12, batch_size=64, shuffle=True, seed=seed)

    # MLP 12-channel
    torch.manual_seed(seed)
    mlp12 = src.ChessMLP(in_channels=12).to(device)
    hist, el, ep = src.train_neural_model(
        mlp12, train_loader_12, val_loader_12, epochs=45, lr=1e-3,
        weight_decay=1e-4, patience=12, device=device, verbose=False,
        model_name=f"MLP12_seed{seed}"
    )
    p_mlp12 = src.predict_model(mlp12, X_test_12, device=device)
    m_mlp12 = src.compute_regression_metrics(y_test, p_mlp12)
    ablation_12_results.append({
        "model": "MLP",
        "channels": 12,
        "seed": seed,
        "test_mae": m_mlp12["MAE"],
        "test_rmse": m_mlp12["RMSE"],
        "best_epoch": ep,
        "train_seconds": round(el, 2)
    })

    # CNN 12-channel
    torch.manual_seed(seed)
    cnn12 = src.ChessCNN(in_channels=12).to(device)
    hist, el, ep = src.train_neural_model(
        cnn12, train_loader_12, val_loader_12, epochs=45, lr=1e-3,
        weight_decay=1e-4, patience=12, device=device, verbose=False,
        model_name=f"CNN12_seed{seed}"
    )
    p_cnn12 = src.predict_model(cnn12, X_test_12, device=device)
    m_cnn12 = src.compute_regression_metrics(y_test, p_cnn12)
    ablation_12_results.append({
        "model": "CNN",
        "channels": 12,
        "seed": seed,
        "test_mae": m_cnn12["MAE"],
        "test_rmse": m_cnn12["RMSE"],
        "best_epoch": ep,
        "train_seconds": round(el, 2)
    })
    print(f"  Seed {seed:4d} | 12-ch MLP MAE: {m_mlp12['MAE']:.4f} | 12-ch CNN MAE: {m_cnn12['MAE']:.4f}")

df_ab12 = pd.DataFrame(ablation_12_results)
ab12_csv_path = "investigation_artifacts/ablation_12channel_metrics.csv"
df_ab12.to_csv(ab12_csv_path, index=False)
print(f"Saved 12-channel ablation metrics to {ab12_csv_path}")

print("\n=== Investigation Experiments Complete! ===")
