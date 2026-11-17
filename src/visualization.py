import os
import sys
os.environ["MPLCONFIGDIR"] = "/tmp"

# Ensure local ./deps is on sys.path
DEPS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "deps"))
if os.path.exists(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)

import chess
import matplotlib.pyplot as plt
import numpy as np

# Unicode chess symbols
PIECE_UNICODE = {
    'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
    'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚'
}

def render_chessboard_png(fen: str, save_path: str, title: str = None, figsize=(4, 4)):
    """
    Renders a chess position from FEN as a publication-ready PNG image.
    Uses alternating square colors with file and rank labels.
    """
    board = chess.Board(fen)
    fig, ax = plt.subplots(figsize=figsize)

    # Board square colors (classic light/dark wood)
    light_sq = "#f0d9b5"
    dark_sq = "#b58863"

    for r in range(8):
        for c in range(8):
            color = light_sq if (r + c) % 2 == 0 else dark_sq
            rect = plt.Rectangle((c, 7 - r), 1, 1, facecolor=color, edgecolor="none")
            ax.add_patch(rect)

            piece = board.piece_at(chess.square(c, 7 - r))
            if piece:
                symbol = PIECE_UNICODE.get(piece.symbol(), piece.symbol())
                # Render piece symbol with distinct text styling
                text_color = "black" if piece.color == chess.BLACK else "#111111"
                ax.text(c + 0.5, 7 - r + 0.5, symbol, fontsize=24,
                        ha="center", va="center", color=text_color, fontweight="bold")

    # File and rank coordinates
    ax.set_xticks(np.arange(0.5, 8.5, 1))
    ax.set_xticklabels(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'], fontsize=10)
    ax.set_yticks(np.arange(0.5, 8.5, 1))
    ax.set_yticklabels(['1', '2', '3', '4', '5', '6', '7', '8'], fontsize=10)

    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(1.5)

    if title:
        ax.set_title(title, fontsize=10, pad=8, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    return save_path
