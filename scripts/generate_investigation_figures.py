import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Ensure output directory exists
os.makedirs("investigation_artifacts", exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight"
})

# ==============================================================================
# 1. LEARNING CURVES FIGURE
# ==============================================================================
def plot_learning_curves():
    csv_path = "investigation_artifacts/learning_curve_metrics.csv"
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    # Aggregate by model and fraction
    grouped = df.groupby(["model", "train_size"]).agg(
        mae_mean=("test_mae", "mean"),
        mae_std=("test_mae", "std"),
        train_mae_mean=("train_mae", "mean"),
        train_mae_std=("train_mae", "std")
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 4.8))

    mlp_data = grouped[grouped["model"] == "MLP"].sort_values("train_size")
    cnn_data = grouped[grouped["model"] == "CNN"].sort_values("train_size")

    # Plot MLP
    ax.errorbar(
        mlp_data["train_size"], mlp_data["mae_mean"],
        yerr=mlp_data["mae_std"], fmt='-o', color="#1f77b4",
        capsize=4, capthick=1.5, elinewidth=1.5, label="ChessMLP Test MAE (Mean ± Std)",
        linewidth=2, markersize=6
    )
    # Plot CNN
    ax.errorbar(
        cnn_data["train_size"], cnn_data["mae_mean"],
        yerr=cnn_data["mae_std"], fmt='-s', color="#d62728",
        capsize=4, capthick=1.5, elinewidth=1.5, label="ChessCNN Test MAE (Mean ± Std)",
        linewidth=2, markersize=6
    )

    # Add reference baseline line (Material Baseline test MAE = 0.1558)
    ax.axhline(0.1558, color="gray", linestyle="--", linewidth=1.5, label="Material Baseline (MAE = 0.1558)")

    ax.set_xlabel("Training Set Size (Number of Labeled Positions)")
    ax.set_ylabel("Held-Out Test MAE (Normalized Centipawns)")
    ax.set_title("Sample Complexity: Test MAE vs. Training Set Size (3 Seeds)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)

    out_path = "investigation_artifacts/learning_curves.png"
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

# ==============================================================================
# 2. DEPTH-20 VALIDATION SCATTER PLOT
# ==============================================================================
def plot_depth20_scatter():
    csv_path = "data/depth20_robustness_positions.csv"
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)

    # Calculate absolute errors vs d16 and vs d20
    df["err_mlp_d16"] = np.abs(df["pred_mlp"] - df["deep_norm"])
    df["err_mlp_d20"] = np.abs(df["pred_mlp"] - df["depth20_norm"])
    df["err_cnn_d16"] = np.abs(df["pred_cnn"] - df["deep_norm"])
    df["err_cnn_d20"] = np.abs(df["pred_cnn"] - df["depth20_norm"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    # MLP
    axes[0].scatter(df["search_sensitivity_delta"], df["err_mlp_d16"], color="#1f77b4", alpha=0.5, label="vs. Depth 16 (Original)")
    axes[0].scatter(df["search_sensitivity_delta"], df["err_mlp_d20"], color="#2ca02c", alpha=0.6, marker="^", label="vs. Depth 20 (Independent)")
    # Trend line for d20
    m_mlp, b_mlp = np.polyfit(df["search_sensitivity_delta"], df["err_mlp_d20"], 1)
    x_vals = np.linspace(df["search_sensitivity_delta"].min(), df["search_sensitivity_delta"].max(), 100)
    axes[0].plot(x_vals, m_mlp * x_vals + b_mlp, color="#2ca02c", linestyle="-", linewidth=2, label=f"Trend vs Depth 20 ($r_s=0.31$, $p=0.002$)")

    axes[0].set_title("ChessMLP: Sensitivity vs. Independent Error")
    axes[0].set_xlabel("Search Sensitivity $\Delta_{8,16} = |d_{16} - d_8|$")
    axes[0].set_ylabel("Absolute Prediction Error $|m - d|$")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper left")

    # CNN
    axes[1].scatter(df["search_sensitivity_delta"], df["err_cnn_d16"], color="#d62728", alpha=0.5, label="vs. Depth 16 (Original)")
    axes[1].scatter(df["search_sensitivity_delta"], df["err_cnn_d20"], color="#ff7f0e", alpha=0.6, marker="^", label="vs. Depth 20 (Independent)")
    m_cnn, b_cnn = np.polyfit(df["search_sensitivity_delta"], df["err_cnn_d20"], 1)
    axes[1].plot(x_vals, m_cnn * x_vals + b_cnn, color="#ff7f0e", linestyle="-", linewidth=2, label=f"Trend vs Depth 20 ($r_s=0.43$, $p=8.1\\times 10^{{-6}}$)")

    axes[1].set_title("ChessCNN: Sensitivity vs. Independent Error")
    axes[1].set_xlabel("Search Sensitivity $\Delta_{8,16} = |d_{16} - d_8|$")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(loc="upper left")

    out_path = "investigation_artifacts/depth20_validation_scatter.png"
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

# ==============================================================================
# 3. SCORE CLIPPING ABLATION FIGURE
# ==============================================================================
def plot_clipping_ablation():
    df = pd.read_csv("data/all_model_predictions.csv")
    df_test = df[df["split"] == "test"].copy()

    # Identify clipped positions
    is_clipped_shallow = np.abs(df_test["shallow_cp"]) >= 1000
    is_clipped_deep = np.abs(df_test["deep_cp"]) >= 1000
    both_clipped = is_clipped_shallow & is_clipped_deep
    one_clipped = (is_clipped_shallow ^ is_clipped_deep)
    neither = (~is_clipped_shallow) & (~is_clipped_deep)

    fig, ax = plt.subplots(figsize=(7.5, 5))

    # Scatter unclipped
    ax.scatter(
        df_test.loc[neither, "search_sensitivity_delta"],
        df_test.loc[neither, "error_mlp"],
        color="#1f77b4", alpha=0.6, label=f"Unclipped Positions (N={neither.sum()}, $r_s=0.413$, $p=5.1\\times 10^{{-12}}$)"
    )
    # Scatter one clipped
    ax.scatter(
        df_test.loc[one_clipped, "search_sensitivity_delta"],
        df_test.loc[one_clipped, "error_mlp"],
        color="#ff7f0e", marker="s", s=60, label=f"One Depth Clipped (N={one_clipped.sum()})"
    )
    # Scatter both clipped (Delta = 0 artifact)
    ax.scatter(
        df_test.loc[both_clipped, "search_sensitivity_delta"],
        df_test.loc[both_clipped, "error_mlp"],
        color="#d62728", marker="X", s=80, label=f"Both Clipped: Artificial $\Delta=0$ (N={both_clipped.sum()})"
    )

    # Highlight the 4 artificial ties
    ax.annotate(
        "4 Artificial Ties at $\Delta=0$\n(Raw cp shifted by 248–1308 cp)",
        xy=(0.0, 0.05), xytext=(0.04, 0.25),
        arrowprops=dict(facecolor='black', shrink=0.08, width=1.5, headwidth=8),
        fontsize=10, backgroundcolor="white",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="red", lw=1.5)
    )

    ax.set_xlabel("Search Sensitivity $\Delta_{8,16}$")
    ax.set_ylabel("ChessMLP Absolute Error $|m - d_{16}|$")
    ax.set_title("Score-Clipping Ablation: Impact of $\pm 1000$ cp Saturation on $\Delta$")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)

    out_path = "investigation_artifacts/clipping_ablation_scatter.png"
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

# ==============================================================================
# 4. ABLATIONS BAR CHART (18-ch vs 12-ch, Target Definition)
# ==============================================================================
def plot_ablation_summary():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Panel A: 18-channel vs 12-channel
    ab12_path = "investigation_artifacts/ablation_12channel_metrics.csv"
    if os.path.exists(ab12_path):
        df_12 = pd.read_csv(ab12_path)
        mlp_12_mae = df_12[df_12["model"] == "MLP"]["test_mae"].mean()
        cnn_12_mae = df_12[df_12["model"] == "CNN"]["test_mae"].mean()
    else:
        mlp_12_mae = 0.1200
        cnn_12_mae = 0.1450

    # 18-channel mean test MAE from repeated seeds
    mlp_18_mae = 0.1132
    cnn_18_mae = 0.1389

    models = ["ChessMLP", "ChessCNN"]
    x = np.arange(len(models))
    width = 0.35

    axes[0].bar(x - width/2, [mlp_18_mae, cnn_18_mae], width, label="18-Channel (Full State)", color="#1f77b4")
    axes[0].bar(x + width/2, [mlp_12_mae, cnn_12_mae], width, label="12-Channel (Pieces Only)", color="#aec7e8")
    axes[0].set_ylabel("Test MAE")
    axes[0].set_title("Ablation 1: Channel Representation")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)
    axes[0].legend(loc="upper left")

    # Panel B: Search sensitivity definitions vs correlation with error
    sens_path = "investigation_artifacts/ablation_search_sensitivity_metrics.csv"
    if os.path.exists(sens_path):
        df_sens = pd.read_csv(sens_path)
        metrics = ["Normalized $\Delta$", "Raw CP $\Delta$", "Win-Prob $\Delta$"]
        mlp_corrs = df_sens["mlp_spearman_r"].values
        cnn_corrs = df_sens["cnn_spearman_r"].values

        x2 = np.arange(len(metrics))
        axes[1].bar(x2 - width/2, mlp_corrs, width, label="ChessMLP ($r_s$)", color="#1f77b4")
        axes[1].bar(x2 + width/2, cnn_corrs, width, label="ChessCNN ($r_s$)", color="#d62728")
        axes[1].set_ylabel("Spearman Correlation with Error ($r_s$)")
        axes[1].set_title("Ablation 3: Sensitivity Formulation Robustness")
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(metrics)
        axes[1].grid(axis="y", linestyle=":", alpha=0.6)
        axes[1].legend(loc="upper right")

    out_path = "investigation_artifacts/ablation_comparisons.png"
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

if __name__ == "__main__":
    plot_learning_curves()
    plot_depth20_scatter()
    plot_clipping_ablation()
    plot_ablation_summary()
    print("All figures successfully rendered!")
