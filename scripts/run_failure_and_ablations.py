import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

# Add repo root and deps to sys.path
sys.path.insert(0, ".")
sys.path.insert(0, "./deps")

import src

os.makedirs("investigation_artifacts", exist_ok=True)
device = src.get_device()
print(f"=== Running Failure Analysis and Controlled Ablations on {device} ===")

# Load data
df = pd.read_csv("data/all_model_predictions.csv")
df_test = df[df["split"] == "test"].copy().reset_index(drop=True)
print(f"Loaded test positions: N = {len(df_test)}")

# ------------------------------------------------------------------------------
# 1. TOP 10 PREDICTION ERRORS (MLP and CNN)
# ------------------------------------------------------------------------------
cols_to_keep = [
    "fen", "phase", "turn", "material_balance", "shallow_cp", "deep_cp",
    "shallow_norm", "deep_norm", "search_sensitivity_delta",
    "pred_mlp", "error_mlp", "pred_cnn", "error_cnn"
]

top10_mlp = df_test.sort_values(by="error_mlp", ascending=False).head(10)[cols_to_keep].copy()
top10_mlp["rank"] = range(1, 11)
top10_mlp.to_csv("investigation_artifacts/failure_top10_mlp.csv", index=False)
print(f"Saved Top 10 MLP errors to investigation_artifacts/failure_top10_mlp.csv")

top10_cnn = df_test.sort_values(by="error_cnn", ascending=False).head(10)[cols_to_keep].copy()
top10_cnn["rank"] = range(1, 11)
top10_cnn.to_csv("investigation_artifacts/failure_top10_cnn.csv", index=False)
print(f"Saved Top 10 CNN errors to investigation_artifacts/failure_top10_cnn.csv")

# ------------------------------------------------------------------------------
# 2. QUADRANT CASE STUDIES
# ------------------------------------------------------------------------------
# Q1: Low Delta (<= 0.01), Low Error (<= 0.05) - Easy Static Position
# Q2: High Delta (>= 0.05), High Error (>= 0.15) - Tactical Horizon Blindspot
# Q3: Low Delta (<= 0.01), High Error (>= 0.15) - Pure Positional Misunderstanding
# Q4: High Delta (>= 0.05), Low Error (<= 0.05) - Tactical Resilience / Concordance

q1_cands = df_test[(df_test["search_sensitivity_delta"] <= 0.01) & (df_test["error_mlp"] <= 0.03)].copy()
q2_cands = df_test[(df_test["search_sensitivity_delta"] >= 0.08) & (df_test["error_mlp"] >= 0.20)].copy()
q3_cands = df_test[(df_test["search_sensitivity_delta"] <= 0.01) & (df_test["error_mlp"] >= 0.15)].copy()
q4_cands = df_test[(df_test["search_sensitivity_delta"] >= 0.08) & (df_test["error_mlp"] <= 0.03)].copy()

print(f"Quadrant candidates counts: Q1={len(q1_cands)}, Q2={len(q2_cands)}, Q3={len(q3_cands)}, Q4={len(q4_cands)}")

quadrant_records = []
quad_info = [
    ("Q1", "Low Sensitivity, Low Error (Static Concordance)", q1_cands.sort_values(by="error_mlp").iloc[0]),
    ("Q2", "High Sensitivity, High Error (Tactical Blindspot)", q2_cands.sort_values(by="error_mlp", ascending=False).iloc[0]),
    ("Q3", "Low Sensitivity, High Error (Positional Misunderstanding)", q3_cands.sort_values(by="error_mlp", ascending=False).iloc[0]),
    ("Q4", "High Sensitivity, Low Error (Tactical Resilience)", q4_cands.sort_values(by="error_mlp").iloc[0]),
]

for q_id, q_name, row in quad_info:
    fen = row["fen"]
    img_path = f"investigation_artifacts/{q_id.lower()}_board.png"
    src.render_chessboard_png(
        fen, img_path,
        title=f"{q_id}: {q_name}\nFEN: {fen[:35]}...\nDelta={row['search_sensitivity_delta']:.3f}, MLP Err={row['error_mlp']:.3f}"
    )
    quadrant_records.append({
        "quadrant": str(q_id),
        "name": str(q_name),
        "fen": str(fen),
        "phase": str(row["phase"]),
        "turn": str(row["turn"]),
        "material_balance": int(row["material_balance"]),
        "shallow_cp": float(row["shallow_cp"]),
        "deep_cp": float(row["deep_cp"]),
        "shallow_norm": float(row["shallow_norm"]),
        "deep_norm": float(row["deep_norm"]),
        "delta": float(row["search_sensitivity_delta"]),
        "pred_mlp": float(row["pred_mlp"]),
        "error_mlp": float(row["error_mlp"]),
        "pred_cnn": float(row["pred_cnn"]),
        "error_cnn": float(row["error_cnn"]),
        "image_path": str(img_path)
    })

df_quad = pd.DataFrame(quadrant_records)
df_quad.to_csv("investigation_artifacts/quadrant_case_studies.csv", index=False)
with open("investigation_artifacts/quadrant_case_studies.json", "w") as f:
    json.dump(quadrant_records, f, indent=2)
print("Saved Quadrant case studies and board images.")

# ------------------------------------------------------------------------------
# 3. ABLATION 2: TARGET FORMULATION (Continuous Centipawn vs Win-Probability)
# ------------------------------------------------------------------------------
print("\n--- Running Ablation 2: Target Formulation ---")
tensors_npz = np.load("data/pilot_evaluations_tensors.npz", allow_pickle=True)
X_all = tensors_npz["tensors"].astype(np.float32)

train_mask = (df["split"] == "train").values
val_mask = (df["split"] == "val").values
test_mask = (df["split"] == "test").values

X_train, X_val, X_test = X_all[train_mask], X_all[val_mask], X_all[test_mask]

# Win probability target: W = 1 / (1 + 10^(-cp/400))
y_train_win = (1.0 / (1.0 + 10.0 ** (-df.loc[train_mask, "deep_cp"].values / 400.0))).astype(np.float32)
y_val_win = (1.0 / (1.0 + 10.0 ** (-df.loc[val_mask, "deep_cp"].values / 400.0))).astype(np.float32)
y_test_win = (1.0 / (1.0 + 10.0 ** (-df.loc[test_mask, "deep_cp"].values / 400.0))).astype(np.float32)

y_train_cp = df.loc[train_mask, "deep_norm"].values.astype(np.float32)
y_val_cp = df.loc[val_mask, "deep_norm"].values.astype(np.float32)
y_test_cp = df.loc[test_mask, "deep_norm"].values.astype(np.float32)

# Train MLP on Win Probability
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

train_ds_win = src.ChessDataset(X_train, y_train_win)
val_ds_win = src.ChessDataset(X_val, y_val_win)
train_loader_win = src.get_seeded_loader(train_ds_win, batch_size=64, shuffle=True, seed=seed)
val_loader_win = src.get_seeded_loader(val_ds_win, batch_size=64, shuffle=False)

mlp_win = src.ChessMLP(in_channels=18).to(device)
hist_win, el_win, ep_win = src.train_neural_model(
    mlp_win, train_loader_win, val_loader_win, epochs=45, lr=1e-3,
    weight_decay=1e-4, patience=12, device=device, verbose=False,
    model_name="MLP_WinProb"
)
preds_win = src.predict_model(mlp_win, X_test, device=device)

# Metrics for win prob
sp_win, p_win = stats.spearmanr(preds_win, y_test_win)
mae_win = float(np.mean(np.abs(preds_win - y_test_win)))
rmse_win = float(np.sqrt(np.mean((preds_win - y_test_win) ** 2)))

# Train MLP on Centipawn (norm)
torch.manual_seed(seed)
np.random.seed(seed)
train_ds_cp = src.ChessDataset(X_train, y_train_cp)
val_ds_cp = src.ChessDataset(X_val, y_val_cp)
train_loader_cp = src.get_seeded_loader(train_ds_cp, batch_size=64, shuffle=True, seed=seed)
val_loader_cp = src.get_seeded_loader(val_ds_cp, batch_size=64, shuffle=False)

mlp_cp = src.ChessMLP(in_channels=18).to(device)
hist_cp, el_cp, ep_cp = src.train_neural_model(
    mlp_cp, train_loader_cp, val_loader_cp, epochs=45, lr=1e-3,
    weight_decay=1e-4, patience=12, device=device, verbose=False,
    model_name="MLP_Centipawn"
)
preds_cp = src.predict_model(mlp_cp, X_test, device=device)

sp_cp, p_cp = stats.spearmanr(preds_cp, y_test_cp)
mae_cp = float(np.mean(np.abs(preds_cp - y_test_cp)))
rmse_cp = float(np.sqrt(np.mean((preds_cp - y_test_cp) ** 2)))

df_target = pd.DataFrame([
    {"target_formulation": "Centipawn-norm [-1, 1]", "test_mae": mae_cp, "test_rmse": rmse_cp, "spearman_rank_corr": sp_cp, "p_value": p_cp},
    {"target_formulation": "Win Probability [0, 1]", "test_mae": mae_win, "test_rmse": rmse_win, "spearman_rank_corr": sp_win, "p_value": p_win}
])
df_target.to_csv("investigation_artifacts/ablation_target_formulation.csv", index=False)
print("Saved target formulation ablation results:")
print(df_target)

# ------------------------------------------------------------------------------
# 4. ABLATION 3: SEARCH SENSITIVITY FORMULATION
# ------------------------------------------------------------------------------
print("\n--- Running Ablation 3: Search Sensitivity Formulation ---")
# Compare:
# 1. Delta_norm = |d16_norm - d8_norm|
# 2. Delta_raw_cp = |deep_cp - shallow_cp|
# 3. Delta_win = |W(d16) - W(d8)|
# Correlation with MLP error and CNN error on test set
delta_norm = df_test["search_sensitivity_delta"].values
delta_cp = np.abs(df_test["deep_cp"].values - df_test["shallow_cp"].values)
w_d16 = 1.0 / (1.0 + 10.0 ** (-df_test["deep_cp"].values / 400.0))
w_d8 = 1.0 / (1.0 + 10.0 ** (-df_test["shallow_cp"].values / 400.0))
delta_win = np.abs(w_d16 - w_d8)

err_mlp = df_test["error_mlp"].values
err_cnn = df_test["error_cnn"].values

sens_results = []
for name, d_vals in [("Delta_norm (|d16 - d8| / 1000)", delta_norm),
                     ("Delta_raw_cp (|cp16 - cp8|)", delta_cp),
                     ("Delta_win (|Win16 - Win8|)", delta_win)]:
    r_mlp, p_mlp = stats.spearmanr(d_vals, err_mlp)
    r_cnn, p_cnn = stats.spearmanr(d_vals, err_cnn)
    sens_results.append({
        "metric_definition": name,
        "mlp_spearman_r": r_mlp,
        "mlp_p_value": p_mlp,
        "cnn_spearman_r": r_cnn,
        "cnn_p_value": p_cnn
    })

df_sens = pd.DataFrame(sens_results)
df_sens.to_csv("investigation_artifacts/ablation_search_sensitivity_metrics.csv", index=False)
print("Saved search sensitivity metrics ablation:")
print(df_sens)

# ------------------------------------------------------------------------------
# 5. ABLATION 4: GAME PHASE STRATIFICATION & SENSITIVITY
# ------------------------------------------------------------------------------
print("\n--- Running Ablation 4: Game Phase Stratification ---")
phase_records = []
for phase in ["Opening", "Middlegame", "Endgame"]:
    sub = df_test[df_test["phase"] == phase]
    n = len(sub)
    if n > 0:
        mae_mlp = np.mean(sub["error_mlp"].values)
        mae_cnn = np.mean(sub["error_cnn"].values)
        mae_mat = np.mean(sub["error_material_baseline"].values)
        mae_ridge = np.mean(sub["error_linear_regression"].values)

        r_mlp, p_mlp = stats.spearmanr(sub["search_sensitivity_delta"].values, sub["error_mlp"].values) if n > 3 else (np.nan, np.nan)
        r_cnn, p_cnn = stats.spearmanr(sub["search_sensitivity_delta"].values, sub["error_cnn"].values) if n > 3 else (np.nan, np.nan)

        phase_records.append({
            "phase": phase,
            "sample_size_N": n,
            "pct_of_test": f"{n / len(df_test) * 100:.1f}%",
            "material_mae": mae_mat,
            "ridge_mae": mae_ridge,
            "mlp_mae": mae_mlp,
            "cnn_mae": mae_cnn,
            "mlp_delta_spearman_r": r_mlp,
            "mlp_delta_p_value": p_mlp,
            "cnn_delta_spearman_r": r_cnn,
            "cnn_delta_p_value": p_cnn,
            "sample_size_note": "Preliminary sample size (interpret with caution)" if n < 30 else "Sufficient sample size"
        })

df_phase = pd.DataFrame(phase_records)
df_phase.to_csv("investigation_artifacts/ablation_game_phase_stratification.csv", index=False)
print("Saved game phase stratification:")
print(df_phase)

print("\n=== All failure and ablation analyses completed! ===")
