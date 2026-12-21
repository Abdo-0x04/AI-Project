"""Easy AI agents: Random (non-deterministic) and Greedy (shortest path)."""

from __future__ import annotations

import random
import time
from typing import Any, Dict, Optional, Tuple

from core import (
    GameState,
    Move,
    get_legal_moves,
    get_legal_pawn_moves,
    shortest_path_length,
)

from .base import Agent


class RandomAgent(Agent):
    """Selects a uniformly random legal move (pawn move or wall placement)."""

    name = "Random"

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def choose_move(self, state: GameState) -> Tuple[Move, Dict[str, Any]]:
        t0 = time.perf_counter()
        moves = get_legal_moves(state)
        move = self._rng.choice(moves)
        return move, {
            "nodes": 1,
            "depth": 0,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


class GreedyAgent(Agent):
    """Moves the pawn along the shortest A* path to its goal row."""

    name = "Greedy"

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed)

    def choose_move(self, state: GameState) -> Tuple[Move, Dict[str, Any]]:
        t0 = time.perf_counter()
        me = state.current_player
        pawn_moves = get_legal_pawn_moves(state, me)

        best_dist = 10**9
        best_moves = []

        for mv in pawn_moves:
            state.make_move(mv)
            dist = shortest_path_length(state, me)
            state.unmake_move()
            if dist is None:
                continue
            if dist < best_dist:
                best_dist = dist
                best_moves = [mv]
            elif dist == best_dist:
                best_moves.append(mv)

        move = self._rng.choice(best_moves) if best_moves else pawn_moves[0]
        return move, {
            "nodes": len(pawn_moves),
            "depth": 1,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }