# Shared modules for chess static evaluation research
from src.encoding import (
    fen_to_tensor_18x8x8,
    fen_to_tensor_12x8x8,
    compute_material_balance,
    classify_game_phase,
    compute_tensor_hash,
    PIECE_ORDER,
    PIECE_VALUES
)
from src.models import ChessMLP, ChessCNN, count_parameters
from src.training import (
    get_device,
    ChessDataset,
    get_seeded_loader,
    train_neural_model,
    predict_model
)
from src.metrics import (
    compute_bootstrap_spearman,
    compute_regression_metrics,
    compute_tertiles
)
from src.visualization import render_chessboard_png
from src.channel_ablation import (
    CONFIG_CHANNELS,
    CUMULATIVE_SEQUENCE,
    DEFAULT_SEEDS,
    get_auxiliary_feature_prevalence,
    run_channel_ablation_experiment,
    aggregate_channel_ablation_results,
    compute_paired_comparisons
)
