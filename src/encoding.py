import sys
import os
import hashlib
import numpy as np

# Ensure local ./deps is on sys.path if chess is installed there
DEPS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "deps"))
if os.path.exists(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)

import chess

PIECE_ORDER = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0
}

def compute_material_balance(board: chess.Board) -> int:
    """Calculates signed material balance from White's perspective."""
    white_mat = sum(len(board.pieces(pt, chess.WHITE)) * val for pt, val in PIECE_VALUES.items())
    black_mat = sum(len(board.pieces(pt, chess.BLACK)) * val for pt, val in PIECE_VALUES.items())
    return white_mat - black_mat

def classify_game_phase(board: chess.Board) -> str:
    """
    Classifies position into Opening, Middlegame, or Endgame using material only.
    Does not depend on fullmove counter (frequently omitted in FEN streams).
    """
    non_pawn_pieces = [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
    total_npm = sum(
        len(board.pieces(pt, color)) * PIECE_VALUES[pt]
        for color in [chess.WHITE, chess.BLACK]
        for pt in non_pawn_pieces
    )
    num_queens = len(board.pieces(chess.QUEEN, chess.WHITE)) + len(board.pieces(chess.QUEEN, chess.BLACK))
    if total_npm <= 26 or (num_queens == 0 and total_npm <= 32):
        return "Endgame"
    if total_npm >= 50:
        return "Opening"
    return "Middlegame"

def fen_to_tensor_18x8x8(fen: str) -> np.ndarray:
    """
    Converts FEN to 18x8x8 binary float32 tensor.
    Channels:
      0-5: White P, N, B, R, Q, K
      6-11: Black p, n, b, r, q, k
      12: Turn (1.0 White, 0.0 Black)
      13-14: White castling (K, Q)
      15-16: Black castling (k, q)
      17: En-passant square (one-hot or all zero)
    """
    board = chess.Board(fen)
    tensor = np.zeros((18, 8, 8), dtype=np.float32)

    # Channels 0-5: White Pieces
    for idx, pt in enumerate(PIECE_ORDER):
        for sq in board.pieces(pt, chess.WHITE):
            row = 7 - chess.square_rank(sq)
            col = chess.square_file(sq)
            tensor[idx, row, col] = 1.0

    # Channels 6-11: Black Pieces
    for idx, pt in enumerate(PIECE_ORDER):
        for sq in board.pieces(pt, chess.BLACK):
            row = 7 - chess.square_rank(sq)
            col = chess.square_file(sq)
            tensor[6 + idx, row, col] = 1.0

    # Channel 12: Turn
    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    # Channels 13-14: White castling rights
    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[14, :, :] = 1.0

    # Channels 15-16: Black castling rights
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[16, :, :] = 1.0

    # Channel 17: En-passant square
    if board.ep_square is not None:
        ep_row = 7 - chess.square_rank(board.ep_square)
        ep_col = chess.square_file(board.ep_square)
        tensor[17, ep_row, ep_col] = 1.0

    return tensor

def fen_to_tensor_12x8x8(fen: str) -> np.ndarray:
    """
    Converts FEN to 12x8x8 binary float32 tensor (piece placement only).
    Used for Ablation 1 (18-channel vs 12-channel input representation).
    """
    tensor_18 = fen_to_tensor_18x8x8(fen)
    return tensor_18[:12, :, :]

def compute_tensor_hash(tensor: np.ndarray) -> str:
    """Computes a deterministic SHA-256 hash of tensor bytes."""
    return hashlib.sha256(tensor.tobytes()).hexdigest()
