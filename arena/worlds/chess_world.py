"""Chess as White against an opponent who plays random legal moves.

A move is two choices on the 64 squares: first the piece, then where it goes.
The agent sees the board as twelve 0/1 planes (one per piece type and colour),
a plane marking the piece already chosen, and whether it is choosing a piece or
a destination. A choice that cannot start or finish a legal move costs a little;
after a few such choices a legal one is made at random, so play always goes on.
Taking material pays its value, losing it costs the same, and the game pays +1
for a win and -1 for a loss. Long games are cut short.
"""
from __future__ import annotations

from typing import Optional

import chess
import numpy as np

from arena.protocol import Action, MotorSpec, NerveSpec
from arena.worlds.base import StepResult, World

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
SCALE = 10.0  # material is paid in tenths, so a queen is worth 0.9


def material(board: chess.Board) -> int:
    """White's material minus Black's."""
    return sum(VALUE[p.piece_type] * (1 if p.color == chess.WHITE else -1)
               for p in board.piece_map().values())


class ChessWorld(World):
    name = "chess"
    nerves = NerveSpec(size=64 * 12 + 64 + 1)
    motor = MotorSpec(size=64)
    TRIES = 4  # wrong choices in a row before a legal one is made at random
    WRONG = -0.01
    MOVES = 80  # own moves before the game is cut short

    def __init__(self, seed: int, split: str) -> None:
        super().__init__(seed, split)
        self.board = chess.Board()
        self.source: Optional[int] = None
        self.tries = 0
        self.moves = 0

    def _obs(self) -> np.ndarray:
        planes = np.zeros((13, 64), dtype=np.float32)
        for square, piece in self.board.piece_map().items():
            planes[(piece.piece_type - 1) + (0 if piece.color == chess.WHITE else 6), square] = 1.0
        if self.source is not None:
            planes[12, self.source] = 1.0
        return np.concatenate([planes.reshape(-1), [float(self.source is not None)]]).astype(np.float32)

    def reset(self) -> np.ndarray:
        self.board = chess.Board()
        self.source, self.tries, self.moves = None, 0, 0
        return self._obs()

    def _legal(self, source: Optional[int] = None) -> list:
        return [m for m in self.board.legal_moves if source is None or m.from_square == source]

    def _wrong(self) -> float:
        self.tries += 1
        return self.WRONG

    def step(self, action: Action) -> StepResult:
        square = int(action)
        if self.source is None:
            return self._choose_piece(square)
        move = next((m for m in self._legal(self.source) if m.to_square == square
                     and m.promotion in (None, chess.QUEEN)), None)
        reward = 0.0
        if move is None:
            reward = self._wrong()
            if self.tries < self.TRIES:
                return self._obs(), reward, False, False
            moves = self._legal(self.source)
            move = moves[int(self.rng.integers(len(moves)))]
        return self._play(move, reward)

    def _choose_piece(self, square: int) -> StepResult:
        if self._legal(square):
            self.source, self.tries = square, 0
            return self._obs(), 0.0, False, False
        reward = self._wrong()
        if self.tries >= self.TRIES:
            moves = self._legal()
            self.source, self.tries = moves[int(self.rng.integers(len(moves)))].from_square, 0
        return self._obs(), reward, False, False

    def _play(self, move: chess.Move, reward: float) -> StepResult:
        before = material(self.board)
        self.board.push(move)
        self.source, self.tries = None, 0
        self.moves += 1
        if not self.board.is_game_over():
            answers = list(self.board.legal_moves)
            self.board.push(answers[int(self.rng.integers(len(answers)))])
        reward += (material(self.board) - before) / SCALE
        if self.board.is_game_over():
            outcome = self.board.outcome()
            won = outcome.winner
            reward += 0.0 if won is None else (1.0 if won == chess.WHITE else -1.0)
            return self._obs(), reward, True, False
        return self._obs(), reward, False, self.moves >= self.MOVES
