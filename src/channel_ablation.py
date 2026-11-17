import os
import sys
import copy
import time
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

# Ensure src and deps are in sys.path
sys.path.insert(0, ".")
sys.path.insert(0, "./deps")

import src
from src.models import ChessCNN, ChessMLP, count_parameters
from src.training import ChessDataset, get_seeded_loader, train_neural_model, predict_model, get_device
from src.metrics import compute_regression_metrics, compute_bootstrap_spearman

# Configuration definitions
CONFIG_CHANNELS = {
    "A": {
        "name": "Pieces only",
        "channels": list(range(0, 12)),
        "num_channels": 12,
        "description": "Channels 0-11: White & Black piece placement only"
    },
    "B": {
        "name": "Pieces + turn",
        "channels": list(range(0, 13)),
        "num_channels": 13,
        "description": "Channels 0-11: Pieces + Channel 12: Active side to move"
    },
    "C": {
        "name": "Pieces + castling",
        "channels": list(range(0, 12)) + [13, 14, 15, 16],
        "num_channels": 16,
        "description": "Channels 0-11: Pieces + Channels 13-16: Castling rights (K, Q, k, q)"
    },
    "D": {
        "name": "Pieces + en passant",
        "channels": list(range(0, 12)) + [17],
        "num_channels": 13,
        "description": "Channels 0-11: Pieces + Channel 17: En-passant target square"
    },
    "E": {
        "name": "Pieces + turn + castling",
        "channels": list(range(0, 17)),
        "num_channels": 17,
        "description": "Channels 0-11: Pieces + Channel 12: Turn + Channels 13-16: Castling"
    },
    "F": {
        "name": "All original features",
        "channels": list(range(0, 18)),
        "num_channels": 18,
        "description": "All 18 original input channels (Full state)"
    }
}

CUMULATIVE_SEQUENCE = ["A", "B", "E", "F"]
DEFAULT_SEEDS = [42, 123, 2026, 7, 99]

def get_auxiliary_feature_prevalence(df_eval: pd.DataFrame, X_all: np.ndarray) -> pd.DataFrame:
    """
    Computes empirical prevalence of all auxiliary features across dataset splits.
    """
    records = []
    splits = ["train", "val", "test"]
    for s in splits:
        mask = (df_eval["split"] == s).values
        sub_X = X_all[mask]
        n = len(sub_X)

        white_turn = float((sub_X[:, 12, 0, 0] > 0.5).mean())
        w_k_cast = float((sub_X[:, 13, 0, 0] > 0.5).mean())
        w_q_cast = float((sub_X[:, 14, 0, 0] > 0.5).mean())
        b_k_cast = float((sub_X[:, 15, 0, 0] > 0.5).mean())
        b_q_cast = float((sub_X[:, 16, 0, 0] > 0.5).mean())
        ep_present = float((sub_X[:, 17, :, :].sum(axis=(1, 2)) > 0.5).mean())
        ep_count = int((sub_X[:, 17, :, :].sum(axis=(1, 2)) > 0.5).sum())

        records.append({
            "split": s,
            "sample_size": n,
            "white_to_move_pct": round(white_turn * 100, 2),
            "black_to_move_pct": round((1.0 - white_turn) * 100, 2),
            "white_k_castling_pct": round(w_k_cast * 100, 2),
            "white_q_castling_pct": round(w_q_cast * 100, 2),
            "black_k_castling_pct": round(b_k_cast * 100, 2),
            "black_q_castling_pct": round(b_q_cast * 100, 2),
            "en_passant_target_pct": round(ep_present * 100, 2),
            "en_passant_target_count": ep_count
        })
    return pd.DataFrame(records)

def run_channel_ablation_experiment(
    X_train_full: np.ndarray,
    y_train: np.ndarray,
    X_val_full: np.ndarray,
    y_val: np.ndarray,
    X_test_full: np.ndarray,
    y_test: np.ndarray,
    seeds=None,
    configs=None,
    model_type="CNN",
    epochs=45,
    patience=12,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=64,
    device=None,
    save_models_dir="final_artifacts/models",
    verbose=True
):
    """
    Executes a controlled ablation over input channel configurations across seeds.
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS
    if configs is None:
        configs = list(CONFIG_CHANNELS.keys())
    if device is None:
        device = get_device()

    os.makedirs(save_models_dir, exist_ok=True)
    all_runs = []
    predictions_dict = {}

    total_runs = len(configs) * len(seeds)
    run_idx = 0

    if verbose:
        print(f"=== Starting Channel Ablation for {model_type} on {device} ===")
        print(f"Configurations: {configs}")
        print(f"Seeds: {seeds} (Total runs: {total_runs})")

    for cfg_id in configs:
        cfg = CONFIG_CHANNELS[cfg_id]
        channels = cfg["channels"]
        num_ch = cfg["num_channels"]

        X_tr = X_train_full[:, channels, :, :]
        X_va = X_val_full[:, channels, :, :]
        X_te = X_test_full[:, channels, :, :]

        val_ds = ChessDataset(X_va, y_val)
        val_loader = get_seeded_loader(val_ds, batch_size=batch_size, shuffle=False)

        for seed in seeds:
            run_idx += 1
            # Deterministic seeding
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            train_ds = ChessDataset(X_tr, y_train)
            train_loader = get_seeded_loader(train_ds, batch_size=batch_size, shuffle=True, seed=seed)

            # Initialize model
            torch.manual_seed(seed)
            if model_type == "CNN":
                model = ChessCNN(in_channels=num_ch)
            else:
                model = ChessMLP(in_channels=num_ch)

            param_count = count_parameters(model)
            model_name = f"{model_type}_cfg{cfg_id}_s{seed}"

            # Train with standardized loop
            hist, elapsed, best_ep = train_neural_model(
                model, train_loader, val_loader,
                epochs=epochs, lr=lr, weight_decay=weight_decay,
                patience=patience, device=device, verbose=False,
                model_name=model_name
            )

            # Save model checkpoint
            model_save_path = os.path.join(save_models_dir, f"{model_name}.pt")
            torch.save(model.state_dict(), model_save_path)

            # Evaluate on train, val, test
            preds_train = predict_model(model, X_tr, device=device)
            preds_val = predict_model(model, X_va, device=device)
            preds_test = predict_model(model, X_te, device=device)

            m_tr = compute_regression_metrics(y_train, preds_train)
            m_va = compute_regression_metrics(y_val, preds_val)
            m_te = compute_regression_metrics(y_test, preds_test)

            sp_r, sp_p, _, _ = compute_bootstrap_spearman(preds_test, y_test, n_boot=200, seed=seed)

            final_train_loss = hist["train_loss"][best_ep - 1] if best_ep <= len(hist["train_loss"]) else hist["train_loss"][-1]
            final_val_loss = hist["val_loss"][best_ep - 1] if best_ep <= len(hist["val_loss"]) else hist["val_loss"][-1]

            run_record = {
                "config_id": cfg_id,
                "config_name": cfg["name"],
                "num_channels": num_ch,
                "channels_list": str(channels),
                "model_type": model_type,
                "seed": seed,
                "train_mae": round(m_tr["MAE"], 6),
                "train_rmse": round(m_tr["RMSE"], 6),
                "val_mae": round(m_va["MAE"], 6),
                "val_rmse": round(m_va["RMSE"], 6),
                "test_mae": round(m_te["MAE"], 6),
                "test_rmse": round(m_te["RMSE"], 6),
                "test_spearman_r": round(sp_r, 6),
                "test_spearman_p": sp_p,
                "best_epoch": best_ep,
                "train_loss_best_epoch": round(final_train_loss, 6),
                "val_loss_best_epoch": round(final_val_loss, 6),
                "train_seconds": round(elapsed, 2),
                "param_count": param_count,
                "checkpoint_path": model_save_path
            }
            all_runs.append(run_record)

            pred_key = f"{model_type}_{cfg_id}_s{seed}"
            predictions_dict[pred_key] = preds_test

            if verbose:
                print(f"[{run_idx:02d}/{total_runs:02d}] {cfg_id} ({cfg['name']:23s}) | Seed {seed:4d} | "
                      f"Test MAE: {m_te['MAE']:.4f} | RMSE: {m_te['RMSE']:.4f} | r_s: {sp_r:.4f} | "
                      f"Best Ep: {best_ep:2d} | Params: {param_count:,d}")

    df_results = pd.DataFrame(all_runs)
    return df_results, predictions_dict

def aggregate_channel_ablation_results(df_runs: pd.DataFrame) -> pd.DataFrame:
    """
    Computes statistical aggregations across seeds for each channel configuration.
    """
    records = []
    for (model_type, cfg_id), group in df_runs.groupby(["model_type", "config_id"]):
        cfg_name = group["config_name"].iloc[0]
        n_ch = group["num_channels"].iloc[0]
        n_seeds = len(group)

        mae_vals = group["test_mae"].values
        rmse_vals = group["test_rmse"].values
        sp_vals = group["test_spearman_r"].values

        mae_mean = float(np.mean(mae_vals))
        mae_std = float(np.std(mae_vals, ddof=1)) if n_seeds > 1 else 0.0
        mae_median = float(np.median(mae_vals))
        mae_min = float(np.min(mae_vals))
        mae_max = float(np.max(mae_vals))

        rmse_mean = float(np.mean(rmse_vals))
        rmse_std = float(np.std(rmse_vals, ddof=1)) if n_seeds > 1 else 0.0

        valid_sp = sp_vals[~np.isnan(sp_vals)]
        if len(valid_sp) > 0:
            sp_mean = float(np.mean(valid_sp))
            sp_std = float(np.std(valid_sp, ddof=1)) if len(valid_sp) > 1 else 0.0
        else:
            sp_mean = np.nan
            sp_std = np.nan

        # 95% Confidence Interval
        if n_seeds > 1:
            sem = mae_std / np.sqrt(n_seeds)
            t_crit = stats.t.ppf(0.975, df=n_seeds - 1)
            ci_low = mae_mean - t_crit * sem
            ci_high = mae_mean + t_crit * sem
        else:
            ci_low, ci_high = np.nan, np.nan

        records.append({
            "model_type": model_type,
            "config_id": cfg_id,
            "config_name": cfg_name,
            "num_channels": n_ch,
            "n_seeds": n_seeds,
            "test_mae_mean": round(mae_mean, 4),
            "test_mae_std": round(mae_std, 4),
            "test_mae_median": round(mae_median, 4),
            "test_mae_best": round(mae_min, 4),
            "test_mae_worst": round(mae_max, 4),
            "test_mae_ci95_low": round(ci_low, 4),
            "test_mae_ci95_high": round(ci_high, 4),
            "test_rmse_mean": round(rmse_mean, 4),
            "test_rmse_std": round(rmse_std, 4),
            "test_spearman_mean": round(sp_mean, 4),
            "test_spearman_std": round(sp_std, 4),
            "avg_best_epoch": round(float(group["best_epoch"].mean()), 1),
            "avg_train_seconds": round(float(group["train_seconds"].mean()), 2),
            "param_count": int(group["param_count"].iloc[0])
        })

    df_agg = pd.DataFrame(records).sort_values(by=["model_type", "num_channels"])
    return df_agg

def compute_paired_comparisons(df_runs: pd.DataFrame, baseline_cfg="A") -> pd.DataFrame:
    """
    Computes paired seed-by-seed differences and Wilcoxon signed-rank tests
    between a baseline configuration and other configurations.
    """
    records = []
    models = df_runs["model_type"].unique()

    for m in models:
        sub_m = df_runs[df_runs["model_type"] == m]
        base_runs = sub_m[sub_m["config_id"] == baseline_cfg].set_index("seed")["test_mae"]

        for cfg_id in sub_m["config_id"].unique():
            if cfg_id == baseline_cfg:
                continue
            comp_runs = sub_m[sub_m["config_id"] == cfg_id].set_index("seed")["test_mae"]
            common_seeds = base_runs.index.intersection(comp_runs.index)

            base_vals = base_runs.loc[common_seeds].values
            comp_vals = comp_runs.loc[common_seeds].values
            diffs = comp_vals - base_vals  # positive diff means comp is worse than baseline

            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0

            # Paired t-test and Wilcoxon
            if len(diffs) >= 3:
                t_stat, t_pval = stats.ttest_rel(comp_vals, base_vals)
                try:
                    w_stat, w_pval = stats.wilcoxon(comp_vals, base_vals)
                except Exception:
                    w_stat, w_pval = np.nan, np.nan
            else:
                t_stat, t_pval = np.nan, np.nan
                w_stat, w_pval = np.nan, np.nan

            records.append({
                "model_type": m,
                "comparison": f"{cfg_id} ({CONFIG_CHANNELS[cfg_id]['name']}) vs. {baseline_cfg} ({CONFIG_CHANNELS[baseline_cfg]['name']})",
                "n_paired_seeds": len(common_seeds),
                "mean_mae_difference": round(mean_diff, 5),
                "std_mae_difference": round(std_diff, 5),
                "paired_t_stat": round(t_stat, 3) if not np.isnan(t_stat) else np.nan,
                "paired_t_pvalue": round(t_pval, 4) if not np.isnan(t_pval) else np.nan,
                "wilcoxon_stat": round(w_stat, 3) if not np.isnan(w_stat) else np.nan,
                "wilcoxon_pvalue": round(w_pval, 4) if not np.isnan(w_pval) else np.nan,
                "interpretation": "Significantly Worse" if (t_pval < 0.05 and mean_diff > 0) else (
                    "Significantly Better" if (t_pval < 0.05 and mean_diff < 0) else "No Significant Difference"
                )
            })

    return pd.DataFrame(records)
