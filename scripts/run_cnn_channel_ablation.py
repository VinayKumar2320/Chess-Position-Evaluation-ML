import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

# Ensure repo root and deps are in sys.path
sys.path.insert(0, ".")
sys.path.insert(0, "./deps")

os.environ["MPLCONFIGDIR"] = "/tmp"

import src
from src.channel_ablation import (
    CONFIG_CHANNELS,
    CUMULATIVE_SEQUENCE,
    DEFAULT_SEEDS,
    get_auxiliary_feature_prevalence,
    run_channel_ablation_experiment,
    aggregate_channel_ablation_results,
    compute_paired_comparisons
)
from src.visualization import render_chessboard_png

print("=== Starting Controlled CNN Input-Channel Ablation Pipeline ===")
start_total_time = time.time()

# Ensure destination directories exist
os.makedirs("final_artifacts/tables", exist_ok=True)
os.makedirs("final_artifacts/figures", exist_ok=True)
os.makedirs("final_artifacts/models", exist_ok=True)
os.makedirs("final_artifacts/metadata", exist_ok=True)

# 1. Load Data
df_eval = pd.read_csv("data/pilot_evaluations.csv")
tensors_npz = np.load("data/pilot_evaluations_tensors.npz", allow_pickle=True)
X_all = tensors_npz["tensors"].astype(np.float32)
y_all = df_eval["deep_norm"].values.astype(np.float32)

train_mask = (df_eval["split"] == "train").values
val_mask = (df_eval["split"] == "val").values
test_mask = (df_eval["split"] == "test").values

X_train, y_train = X_all[train_mask], y_all[train_mask]
X_val, y_val = X_all[val_mask], y_all[val_mask]
X_test, y_test = X_all[test_mask], y_all[test_mask]

device = src.get_device()
print(f"Device: {device}")
print(f"Dataset partitions: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# ------------------------------------------------------------------------------
# 2. Auxiliary Feature Prevalence Analysis (Section 4.1)
# ------------------------------------------------------------------------------
print("\n--- 2. Computing Auxiliary Feature Prevalence Across Splits ---")
df_prev = get_auxiliary_feature_prevalence(df_eval, X_all)
df_prev.to_csv("final_artifacts/tables/auxiliary_feature_prevalence.csv", index=False)
print(df_prev.to_string(index=False))

# ------------------------------------------------------------------------------
# 3. Controlled CNN Input-Channel Ablation (Section 3)
# ------------------------------------------------------------------------------
print("\n--- 3. Running Controlled CNN Input-Channel Ablation (6 Configs x 5 Seeds = 30 Runs) ---")
cnn_all_runs_path = "final_artifacts/tables/cnn_channel_ablation_all_runs.csv"
if os.path.exists(cnn_all_runs_path) and os.path.getsize(cnn_all_runs_path) > 100:
    print(f"Loading cached CNN runs from {cnn_all_runs_path}...")
    df_cnn_runs = pd.read_csv(cnn_all_runs_path)
    cnn_preds_dict = {}
    for cfg in ["A", "B", "C", "D", "E", "F"]:
        chs = CONFIG_CHANNELS[cfg]["channels"]
        X_test_cfg = X_test[:, chs, :, :]
        for s in DEFAULT_SEEDS:
            m_path = f"final_artifacts/models/CNN_cfg{cfg}_s{s}.pt"
            if os.path.exists(m_path):
                m = src.ChessCNN(in_channels=len(chs)).to(device)
                m.load_state_dict(torch.load(m_path, map_location=device))
                cnn_preds_dict[f"CNN_{cfg}_s{s}"] = src.predict_model(m, X_test_cfg, device=device)
else:
    df_cnn_runs, cnn_preds_dict = run_channel_ablation_experiment(
        X_train, y_train, X_val, y_val, X_test, y_test,
        seeds=DEFAULT_SEEDS,
        configs=["A", "B", "C", "D", "E", "F"],
        model_type="CNN",
        epochs=45, patience=12, lr=1e-3, weight_decay=1e-4, batch_size=64,
        device=device, save_models_dir="final_artifacts/models", verbose=True
    )
    df_cnn_runs.to_csv(cnn_all_runs_path, index=False)
    print("Saved run-by-run CNN results to final_artifacts/tables/cnn_channel_ablation_all_runs.csv")

# Statistical aggregation
df_cnn_summary = aggregate_channel_ablation_results(df_cnn_runs)
df_cnn_summary.to_csv("final_artifacts/tables/cnn_channel_ablation_summary.csv", index=False)
print("\n=== CNN Channel Ablation Summary Across 5 Seeds ===")
print(df_cnn_summary[["config_id", "config_name", "num_channels", "test_mae_mean", "test_mae_std", "test_mae_best", "test_mae_worst", "test_rmse_mean", "test_spearman_mean", "param_count"]].to_string(index=False))

# Paired Comparisons vs Config A (Pieces Only)
df_cnn_paired = compute_paired_comparisons(df_cnn_runs, baseline_cfg="A")
df_cnn_paired.to_csv("final_artifacts/tables/cnn_paired_comparisons.csv", index=False)
print("\n=== Paired Statistical Comparisons vs. Config A (Pieces Only) ===")
print(df_cnn_paired.to_string(index=False))

# Cumulative Sequence Analysis: 12 -> 13 -> 17 -> 18
df_cnn_cum = df_cnn_summary[df_cnn_summary["config_id"].isin(CUMULATIVE_SEQUENCE)].sort_values("num_channels")
df_cnn_cum.to_csv("final_artifacts/tables/cnn_cumulative_addition.csv", index=False)

# ------------------------------------------------------------------------------
# 4. Architecture Interaction Test on ChessMLP (Section 5.3)
# ------------------------------------------------------------------------------
print("\n--- 4. Running Architecture Interaction Test on ChessMLP (6 Configs x 5 Seeds = 30 Runs) ---")
mlp_all_runs_path = "final_artifacts/tables/mlp_channel_ablation_all_runs.csv"
if os.path.exists(mlp_all_runs_path) and os.path.getsize(mlp_all_runs_path) > 100:
    print(f"Loading cached MLP runs from {mlp_all_runs_path}...")
    df_mlp_runs = pd.read_csv(mlp_all_runs_path)
    mlp_preds_dict = {}
else:
    df_mlp_runs, mlp_preds_dict = run_channel_ablation_experiment(
        X_train, y_train, X_val, y_val, X_test, y_test,
        seeds=DEFAULT_SEEDS,
        configs=["A", "B", "C", "D", "E", "F"],
        model_type="MLP",
        epochs=45, patience=12, lr=1e-3, weight_decay=1e-4, batch_size=64,
        device=device, save_models_dir="final_artifacts/models", verbose=True
    )
    df_mlp_runs.to_csv(mlp_all_runs_path, index=False)

df_mlp_summary = aggregate_channel_ablation_results(df_mlp_runs)
df_mlp_summary.to_csv("final_artifacts/tables/mlp_channel_ablation_summary.csv", index=False)
print("\n=== MLP Channel Ablation Summary Across 5 Seeds ===")
print(df_mlp_summary[["config_id", "config_name", "num_channels", "test_mae_mean", "test_mae_std", "test_rmse_mean", "test_spearman_mean", "param_count"]].to_string(index=False))

df_mlp_paired = compute_paired_comparisons(df_mlp_runs, baseline_cfg="A")
df_mlp_paired.to_csv("final_artifacts/tables/mlp_paired_comparisons.csv", index=False)

# ------------------------------------------------------------------------------
# 5. Per-Position Error Analysis (Section 4.3)
# ------------------------------------------------------------------------------
print("\n--- 5. Computing Per-Position Error Analysis on Held-Out Test Set ---")
df_test_pos = df_eval[df_eval["split"] == "test"].copy().reset_index(drop=True)

# Compute mean predictions across all 5 seeds for 12-channel (A) and 18-channel (F)
cnn_12_preds = np.mean([cnn_preds_dict[f"CNN_A_s{s}"] for s in DEFAULT_SEEDS], axis=0)
cnn_18_preds = np.mean([cnn_preds_dict[f"CNN_F_s{s}"] for s in DEFAULT_SEEDS], axis=0)
cnn_turn_preds = np.mean([cnn_preds_dict[f"CNN_B_s{s}"] for s in DEFAULT_SEEDS], axis=0)
cnn_cast_preds = np.mean([cnn_preds_dict[f"CNN_C_s{s}"] for s in DEFAULT_SEEDS], axis=0)

df_test_pos["pred_cnn_12ch"] = cnn_12_preds
df_test_pos["pred_cnn_18ch"] = cnn_18_preds
df_test_pos["error_cnn_12ch"] = np.abs(cnn_12_preds - y_test)
df_test_pos["error_cnn_18ch"] = np.abs(cnn_18_preds - y_test)
df_test_pos["delta_error_18_minus_12"] = df_test_pos["error_cnn_18ch"] - df_test_pos["error_cnn_12ch"]

# Extract auxiliary features
df_test_pos["is_white_turn"] = (X_test[:, 12, 0, 0] > 0.5).astype(int)
df_test_pos["has_white_k_castling"] = (X_test[:, 13, 0, 0] > 0.5).astype(int)
df_test_pos["has_white_q_castling"] = (X_test[:, 14, 0, 0] > 0.5).astype(int)
df_test_pos["has_black_k_castling"] = (X_test[:, 15, 0, 0] > 0.5).astype(int)
df_test_pos["has_black_q_castling"] = (X_test[:, 16, 0, 0] > 0.5).astype(int)
df_test_pos["total_castling_rights"] = (
    df_test_pos["has_white_k_castling"] + df_test_pos["has_white_q_castling"] +
    df_test_pos["has_black_k_castling"] + df_test_pos["has_black_q_castling"]
)
df_test_pos["has_en_passant"] = (X_test[:, 17, :, :].sum(axis=(1, 2)) > 0.5).astype(int)

# Count positions where 12-ch is better vs 18-ch
n_12_better = (df_test_pos["delta_error_18_minus_12"] > 0.005).sum()
n_18_better = (df_test_pos["delta_error_18_minus_12"] < -0.005).sum()
n_equal = len(df_test_pos) - n_12_better - n_18_better

print(f"Per-position breakdown on Test Set (N={len(df_test_pos)}):")
print(f"  12-Channel CNN substantially better (>0.005 lower error): {n_12_better} positions ({n_12_better/len(df_test_pos)*100:.1f}%)")
print(f"  18-Channel CNN substantially better (>0.005 lower error): {n_18_better} positions ({n_18_better/len(df_test_pos)*100:.1f}%)")
print(f"  Roughly equal (|diff| <= 0.005):                          {n_equal} positions ({n_equal/len(df_test_pos)*100:.1f}%)")

cols_export = [
    "fen", "phase", "turn", "material_balance", "deep_cp", "deep_norm",
    "pred_cnn_12ch", "error_cnn_12ch", "pred_cnn_18ch", "error_cnn_18ch",
    "delta_error_18_minus_12", "is_white_turn", "total_castling_rights", "has_en_passant"
]
df_test_pos[cols_export].to_csv("final_artifacts/tables/per_position_channel_analysis.csv", index=False)

# Top 5 where 12ch is better, and Top 5 where 18ch is better
top_12_better = df_test_pos.sort_values(by="delta_error_18_minus_12", ascending=False).head(5)[cols_export]
top_18_better = df_test_pos.sort_values(by="delta_error_18_minus_12", ascending=True).head(5)[cols_export]

df_top_diff = pd.concat([
    top_12_better.assign(category="12ch Substantially Better"),
    top_18_better.assign(category="18ch Substantially Better")
])
df_top_diff.to_csv("final_artifacts/tables/top_differential_positions.csv", index=False)

# ------------------------------------------------------------------------------
# 6. Render Representative Chessboard Diagrams (Section 4.4)
# ------------------------------------------------------------------------------
print("\n--- 6. Rendering Representative Chessboard Diagrams ---")

# 1. Position where 12-ch is substantially better
row_12_better = top_12_better.iloc[0]
fen_12_better = row_12_better["fen"]
render_chessboard_png(
    fen_12_better,
    "final_artifacts/figures/case_study_12ch_better.png",
    title=f"Case 1: 12-Channel CNN Substantially Better\n12-ch Err: {row_12_better['error_cnn_12ch']:.3f} vs. 18-ch Err: {row_12_better['error_cnn_18ch']:.3f} (&Delta;Err: +{row_12_better['delta_error_18_minus_12']:.3f})\nFEN: {fen_12_better[:32]}..."
)

# 2. Position where 18-ch is substantially better
row_18_better = top_18_better.iloc[0]
fen_18_better = row_18_better["fen"]
render_chessboard_png(
    fen_18_better,
    "final_artifacts/figures/case_study_18ch_better.png",
    title=f"Case 2: 18-Channel CNN Substantially Better\n18-ch Err: {row_18_better['error_cnn_18ch']:.3f} vs. 12-ch Err: {row_18_better['error_cnn_12ch']:.3f} (&Delta;Err: {row_18_better['delta_error_18_minus_12']:.3f})\nFEN: {fen_18_better[:32]}..."
)

# 3. Position with castling rights
pos_castling = df_test_pos[df_test_pos["total_castling_rights"] == 4].iloc[0]
render_chessboard_png(
    pos_castling["fen"],
    "final_artifacts/figures/case_study_castling.png",
    title=f"Case 3: All 4 Castling Rights Active\nTurn: {pos_castling['turn'].capitalize()} | 12ch Err: {pos_castling['error_cnn_12ch']:.3f} | 18ch Err: {pos_castling['error_cnn_18ch']:.3f}\nFEN: {pos_castling['fen'][:32]}..."
)

# 4. Position with en-passant target (check test set first, else train set)
if df_test_pos["has_en_passant"].sum() > 0:
    pos_ep = df_test_pos[df_test_pos["has_en_passant"] > 0].iloc[0]
    ep_note = "Test Set Position"
else:
    # Use one of the 2 training positions with en-passant
    train_df = df_eval[df_eval["split"] == "train"].copy().reset_index(drop=True)
    train_has_ep = (X_train[:, 17, :, :].sum(axis=(1, 2)) > 0.5)
    pos_ep = train_df[train_has_ep].iloc[0]
    ep_note = "Train Set Position (0 en-passant positions in test split)"

render_chessboard_png(
    pos_ep["fen"],
    "final_artifacts/figures/case_study_en_passant.png",
    title=f"Case 4: En-Passant Target Active ({ep_note})\nFEN: {pos_ep['fen'][:32]}..."
)
print("Rendered 4 representative chessboard diagrams.")

# ------------------------------------------------------------------------------
# 7. Additional Diagnostic: Auxiliary Feature Shuffling (Section 5.2)
# ------------------------------------------------------------------------------
print("\n--- 7. Running Auxiliary Feature Shuffling Diagnostics ---")
shuff_csv_path = "final_artifacts/tables/auxiliary_shuffling_diagnostics.csv"
if os.path.exists(shuff_csv_path) and os.path.getsize(shuff_csv_path) > 50:
    print(f"Loading cached shuffling diagnostics from {shuff_csv_path}...")
    df_shuff = pd.read_csv(shuff_csv_path)
    print("=== Auxiliary Shuffling Diagnostics Summary ===")
    print(df_shuff.mean().to_frame("mean").T.to_string())
else:
    # Evaluate 18-channel model at inference time with:
    # A) Unmodified 18-channel test set
    # B) Shuffled turn plane (channel 12 randomly permuted across test positions)
    # C) Shuffled castling planes (channels 13-16 permuted)
    # D) Zeroed-out auxiliary planes (channels 12-17 set to 0.0)

    shuff_records = []
    for seed in DEFAULT_SEEDS:
        # Load trained 18-channel model
        model_path = f"final_artifacts/models/CNN_cfgF_s{seed}.pt"
        model = src.ChessCNN(in_channels=18).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()

        # Base test evaluation
        base_preds = src.predict_model(model, X_test, device=device)
        base_m = src.compute_regression_metrics(y_test, base_preds)

        # 1. Shuffled Turn
        X_shuff_turn = X_test.copy()
        rng = np.random.RandomState(seed)
        perm_idx = rng.permutation(len(X_test))
        X_shuff_turn[:, 12, :, :] = X_test[perm_idx, 12, :, :]
        turn_preds = src.predict_model(model, X_shuff_turn, device=device)
        turn_m = src.compute_regression_metrics(y_test, turn_preds)

        # 2. Shuffled Castling
        X_shuff_cast = X_test.copy()
        X_shuff_cast[:, 13:17, :, :] = X_test[perm_idx, 13:17, :, :]
        cast_preds = src.predict_model(model, X_shuff_cast, device=device)
        cast_m = src.compute_regression_metrics(y_test, cast_preds)

        # 3. Zeroed Auxiliary Planes (Inference with all aux channels = 0)
        X_zero_aux = X_test.copy()
        X_zero_aux[:, 12:18, :, :] = 0.0
        zero_preds = src.predict_model(model, X_zero_aux, device=device)
        zero_m = src.compute_regression_metrics(y_test, zero_preds)

        shuff_records.append({
            "seed": seed,
            "base_test_mae": base_m["MAE"],
            "shuffled_turn_mae": turn_m["MAE"],
            "turn_mae_impact": turn_m["MAE"] - base_m["MAE"],
            "shuffled_castling_mae": cast_m["MAE"],
            "castling_mae_impact": cast_m["MAE"] - base_m["MAE"],
            "zeroed_aux_mae": zero_m["MAE"],
            "zeroed_aux_mae_impact": zero_m["MAE"] - base_m["MAE"]
        })

    df_shuff = pd.DataFrame(shuff_records)
    df_shuff.to_csv(shuff_csv_path, index=False)
    print("=== Auxiliary Shuffling Diagnostics Summary ===")
    print(df_shuff.mean().to_frame("mean").T.to_string())

# ------------------------------------------------------------------------------
# 8. Channel Scaling / Constant Plane Diagnostic (Section 5.1)
# ------------------------------------------------------------------------------
print("\n--- 8. Running Channel Normalization / Spatial Scaling Diagnostic ---")
# In the standard encoding, auxiliary channels 12-16 are full 8x8 planes of 1.0 (64 ones).
# We test a scaled representation where auxiliary planes are scaled by 1/64 (so their sum is 1.0)
# or centered (-0.5 / +0.5).
X_train_scaled = X_train.copy()
X_val_scaled = X_val.copy()
X_test_scaled = X_test.copy()

# Scale uniform planes 12-16 by 0.125 (or 1/8) so total energy matches localized pieces
X_train_scaled[:, 12:17, :, :] *= 0.125
X_val_scaled[:, 12:17, :, :] *= 0.125
X_test_scaled[:, 12:17, :, :] *= 0.125

scaled_records = []
for seed in DEFAULT_SEEDS:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_ds = src.ChessDataset(X_train_scaled, y_train)
    val_ds = src.ChessDataset(X_val_scaled, y_val)
    train_loader = src.get_seeded_loader(train_ds, batch_size=64, shuffle=True, seed=seed)
    val_loader = src.get_seeded_loader(val_ds, batch_size=64, shuffle=False)

    model_scaled = src.ChessCNN(in_channels=18).to(device)
    hist, el, best_ep = src.train_neural_model(
        model_scaled, train_loader, val_loader, epochs=45, lr=1e-3,
        weight_decay=1e-4, patience=12, device=device, verbose=False,
        model_name=f"CNN_scaled_s{seed}"
    )
    p_sc = src.predict_model(model_scaled, X_test_scaled, device=device)
    m_sc = src.compute_regression_metrics(y_test, p_sc)
    scaled_records.append({
        "seed": seed,
        "scaled_test_mae": m_sc["MAE"],
        "scaled_test_rmse": m_sc["RMSE"],
        "best_epoch": best_ep
    })

df_scaled = pd.DataFrame(scaled_records)
df_scaled.to_csv("final_artifacts/tables/channel_scaling_diagnostics.csv", index=False)
print(f"Scaled 18-channel CNN Test MAE across 5 seeds: {df_scaled['scaled_test_mae'].mean():.4f} ± {df_scaled['scaled_test_mae'].std():.4f}")

# ------------------------------------------------------------------------------
# 9. Generate Publication Research Figures (Section 7)
# ------------------------------------------------------------------------------
print("\n--- 9. Generating Publication Figures ---")
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

# FIGURE 1: CNN MAE vs Input-Channel Configuration with Seed Variability
fig, ax = plt.subplots(figsize=(8, 4.8))
cfg_order = ["A", "B", "C", "D", "E", "F"]
x_pos = np.arange(len(cfg_order))
summary_cfg = df_cnn_summary.set_index("config_id").loc[cfg_order]

bars = ax.bar(
    x_pos, summary_cfg["test_mae_mean"],
    yerr=summary_cfg["test_mae_std"], capsize=5,
    color=["#2b6cb0", "#3182ce", "#4299e1", "#63b3ed", "#dd6b20", "#c53030"],
    edgecolor="#2d3748", linewidth=1.2, alpha=0.9
)
# Overlay individual seed points
for idx, cid in enumerate(cfg_order):
    seed_maes = df_cnn_runs[df_cnn_runs["config_id"] == cid]["test_mae"].values
    ax.scatter([idx] * len(seed_maes), seed_maes, color="black", zorder=4, s=30, alpha=0.7)

ax.set_xticks(x_pos)
ax.set_xticklabels([f"{cid}: {CONFIG_CHANNELS[cid]['name']}\n({summary_cfg.loc[cid, 'num_channels']} ch)" for cid in cfg_order])
ax.set_ylabel("Held-Out Test MAE (Normalized Centipawns)")
ax.set_title("CNN Test MAE Across Input-Channel Configurations (5 Seeds, Mean ± Std)")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.axhline(0.1558, color="gray", linestyle="--", linewidth=1.2, label="Material Baseline (0.1558)")
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig("final_artifacts/figures/fig1_cnn_mae_by_configuration.png")
plt.close()

# FIGURE 2: CNN RMSE vs Input-Channel Configuration
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.bar(
    x_pos, summary_cfg["test_rmse_mean"],
    yerr=summary_cfg["test_rmse_std"], capsize=5,
    color="#4a5568", edgecolor="#1a202c", linewidth=1.2, alpha=0.85
)
ax.set_xticks(x_pos)
ax.set_xticklabels([f"{cid}\n({summary_cfg.loc[cid, 'num_channels']} ch)" for cid in cfg_order])
ax.set_ylabel("Held-Out Test RMSE")
ax.set_title("CNN Test RMSE Across Input-Channel Configurations (5 Seeds)")
ax.grid(axis="y", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("final_artifacts/figures/fig2_cnn_rmse_by_configuration.png")
plt.close()

# FIGURE 3: Per-Seed Comparison: 12-Channel vs 18-Channel (CNN & MLP)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
seeds_arr = np.array(DEFAULT_SEEDS)
x_seeds = np.arange(len(seeds_arr))
width = 0.35

# Panel A: CNN
cnn_12_seeds = df_cnn_runs[df_cnn_runs["config_id"] == "A"].set_index("seed").loc[seeds_arr]["test_mae"].values
cnn_18_seeds = df_cnn_runs[df_cnn_runs["config_id"] == "F"].set_index("seed").loc[seeds_arr]["test_mae"].values
axes[0].bar(x_seeds - width/2, cnn_12_seeds, width, label="12-ch (Pieces only)", color="#2b6cb0")
axes[0].bar(x_seeds + width/2, cnn_18_seeds, width, label="18-ch (All features)", color="#c53030")
axes[0].set_xticks(x_seeds)
axes[0].set_xticklabels([f"Seed {s}" for s in seeds_arr])
axes[0].set_ylabel("Held-Out Test MAE")
axes[0].set_title("CNN: 12-Channel vs. 18-Channel Across 5 Seeds")
axes[0].grid(axis="y", linestyle=":", alpha=0.6)
axes[0].legend(loc="upper left")

# Panel B: MLP
mlp_12_seeds = df_mlp_runs[df_mlp_runs["config_id"] == "A"].set_index("seed").loc[seeds_arr]["test_mae"].values
mlp_18_seeds = df_mlp_runs[df_mlp_runs["config_id"] == "F"].set_index("seed").loc[seeds_arr]["test_mae"].values
axes[1].bar(x_seeds - width/2, mlp_12_seeds, width, label="12-ch (Pieces only)", color="#2b6cb0")
axes[1].bar(x_seeds + width/2, mlp_18_seeds, width, label="18-ch (All features)", color="#dd6b20")
axes[1].set_xticks(x_seeds)
axes[1].set_xticklabels([f"Seed {s}" for s in seeds_arr])
axes[1].set_title("MLP: 12-Channel vs. 18-Channel Across 5 Seeds")
axes[1].grid(axis="y", linestyle=":", alpha=0.6)
axes[1].legend(loc="upper left")

plt.tight_layout()
plt.savefig("final_artifacts/figures/fig3_per_seed_12ch_vs_18ch.png")
plt.close()

# FIGURE 4: Auxiliary Feature Prevalence by Dataset Split
fig, ax = plt.subplots(figsize=(8, 4.5))
features = ["White Turn", "White O-O", "White O-O-O", "Black O-O", "Black O-O-O", "En Passant"]
feat_keys = [
    "white_to_move_pct", "white_k_castling_pct", "white_q_castling_pct",
    "black_k_castling_pct", "black_q_castling_pct", "en_passant_target_pct"
]
x_f = np.arange(len(features))
w_bar = 0.25
splits = ["train", "val", "test"]
colors_sp = ["#2b6cb0", "#38a169", "#dd6b20"]

for i, sp in enumerate(splits):
    row = df_prev[df_prev["split"] == sp].iloc[0]
    vals = [row[k] for k in feat_keys]
    ax.bar(x_f + (i - 1) * w_bar, vals, w_bar, label=f"{sp.capitalize()} ({row['sample_size']})", color=colors_sp[i])

ax.set_xticks(x_f)
ax.set_xticklabels(features, rotation=15)
ax.set_ylabel("Prevalence (%)")
ax.set_title("Auxiliary Feature Prevalence Across Dataset Partitions")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("final_artifacts/figures/fig4_feature_prevalence_by_split.png")
plt.close()

# FIGURE 5: Per-Position Error Difference (18ch Error - 12ch Error)
fig, ax = plt.subplots(figsize=(8, 4.5))
diffs = df_test_pos["delta_error_18_minus_12"].values
sorted_idx = np.argsort(diffs)
sorted_diffs = diffs[sorted_idx]

colors_diff = np.where(sorted_diffs > 0, "#c53030", "#2b6cb0")
ax.bar(range(len(sorted_diffs)), sorted_diffs, color=colors_diff, width=1.0)
ax.axhline(0, color="black", linewidth=1.0)
ax.set_xlabel("Held-Out Test Positions (Sorted by Error Difference)")
ax.set_ylabel("Error Difference (18-ch Error - 12-ch Error)")
ax.set_title(f"Per-Position Error Shift: Red = 12-ch Better ({n_12_better}), Blue = 18-ch Better ({n_18_better})")
ax.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("final_artifacts/figures/fig5_per_position_error_difference.png")
plt.close()

# FIGURE 6: Cumulative Feature Addition Sequence
fig, ax = plt.subplots(figsize=(7, 4.2))
cum_cfg_ids = ["A", "B", "E", "F"]
cum_labels = ["12 ch\n(Pieces)", "+ Turn\n(13 ch)", "+ Castling\n(17 ch)", "+ En-Passant\n(18 ch)"]
cum_maes = [df_cnn_summary.set_index("config_id").loc[cid, "test_mae_mean"] for cid in cum_cfg_ids]
cum_stds = [df_cnn_summary.set_index("config_id").loc[cid, "test_mae_std"] for cid in cum_cfg_ids]

ax.errorbar(
    range(len(cum_cfg_ids)), cum_maes, yerr=cum_stds,
    fmt="-o", color="#2b6cb0", ecolor="#c53030", elinewidth=2, capsize=5,
    linewidth=2, markersize=7, label="CNN Test MAE (Mean ± Std)"
)
ax.set_xticks(range(len(cum_cfg_ids)))
ax.set_xticklabels(cum_labels)
ax.set_ylabel("Held-Out Test MAE")
ax.set_title("Cumulative Feature Addition Sequence for ChessCNN")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig("final_artifacts/figures/fig6_cumulative_feature_addition.png")
plt.close()

# FIGURE 7: Consolidated Summary Comparison (CNN vs MLP across all configs)
fig, ax = plt.subplots(figsize=(9, 4.8))
x_all = np.arange(len(cfg_order))
w_all = 0.35
cnn_means = df_cnn_summary.set_index("config_id").loc[cfg_order, "test_mae_mean"].values
cnn_stds = df_cnn_summary.set_index("config_id").loc[cfg_order, "test_mae_std"].values
mlp_means = df_mlp_summary.set_index("config_id").loc[cfg_order, "test_mae_mean"].values
mlp_stds = df_mlp_summary.set_index("config_id").loc[cfg_order, "test_mae_std"].values

ax.bar(x_all - w_all/2, cnn_means, w_all, yerr=cnn_stds, capsize=4, label="ChessCNN (3-layer Conv)", color="#3182ce")
ax.bar(x_all + w_all/2, mlp_means, w_all, yerr=mlp_stds, capsize=4, label="ChessMLP (Dense)", color="#dd6b20")

ax.set_xticks(x_all)
ax.set_xticklabels([f"{cid}: {CONFIG_CHANNELS[cid]['name']}\n({summary_cfg.loc[cid, 'num_channels']} ch)" for cid in cfg_order])
ax.set_ylabel("Held-Out Test MAE")
ax.set_title("Consolidated Comparison: ChessCNN vs. ChessMLP Across All Configurations")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.axhline(0.1558, color="gray", linestyle="--", linewidth=1.2, label="Material Baseline (0.1558)")
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig("final_artifacts/figures/fig7_consolidated_cnn_vs_mlp.png")
plt.close()

print("All 7 publication research figures successfully rendered and saved to final_artifacts/figures/!")

# Save experiment metadata
metadata = {
    "dataset": "Lichess Chess Position Evaluations (Pilot Subset N=2,000 / Continuous N=1,801)",
    "splits": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
    "seeds": DEFAULT_SEEDS,
    "configurations": CONFIG_CHANNELS,
    "cumulative_sequence": CUMULATIVE_SEQUENCE,
    "device": str(device),
    "total_execution_seconds": round(time.time() - start_total_time, 2)
}
with open("final_artifacts/metadata/experiment_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n=== Entire Channel Ablation Pipeline Finished in {metadata['total_execution_seconds']} seconds! ===")
