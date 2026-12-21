"""Adversarial search agents: Minimax (Medium) and Alpha-Beta + Iterative Deepening (Hard)."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from core import (
    GameState,
    Move,
    WALL_GRID_SIZE,
    get_legal_pawn_moves,
    is_game_over,
    is_valid_wall_placement,
    shortest_path,
    shortest_path_length,
)
from core.pathfinding import path_to_edges, wall_intersects_path

from .base import Agent
from .eval import DEFAULT_WEIGHTS, evaluate


class _SearchTimeout(Exception):
    """Raised internally when the iterative-deepening deadline is reached."""


def _is_near_pawn(wr: int, wc: int, pawn: Tuple[int, int], radius: int = 1) -> bool:
    """True if wall anchor (wr, wc) is within `radius` squares of `pawn`."""
    pr, pc = pawn
    return abs(wr - pr) <= radius and abs(wc - pc) <= radius


def get_ordered_moves(
    state: GameState,
    preferred_move: Optional[Move] = None,
    relevant_walls_only: bool = True,
) -> List[Move]:
    """Generate and order legal moves to maximize alpha-beta cutoffs.

    Ordering:
      1. `preferred_move` from previous iterative-deepening depth (if legal)
      2. Pawn moves sorted by shortest remaining distance to goal
      3. Candidate walls intersecting the opponent's shortest path
      4. (Optional) other nearby legal walls; full wall set if `relevant_walls_only=False`
    """
    me = state.current_player
    opp = 1 - me
    pawn_moves = get_legal_pawn_moves(state, me)

    # Order pawn moves by progress toward goal
    scored_pawns: List[Tuple[int, Move]] = []
    for mv in pawn_moves:
        state.make_move(mv)
        d = shortest_path_length(state, me)
        state.unmake_move()
        scored_pawns.append((d if d is not None else 999, mv))
    scored_pawns.sort(key=lambda x: x[0])
    ordered: List[Move] = [mv for _, mv in scored_pawns]

    # Candidate walls
    if state.walls_left[me] > 0:
        p0_path = shortest_path(state, 0)
        p1_path = shortest_path(state, 1)
        if p0_path is not None and p1_path is not None:
            e0 = path_to_edges(p0_path)
            e1 = path_to_edges(p1_path)
            opp_edges = e1 if me == 0 else e0
            edge_sets = (e0, e1)

            blocking_walls: List[Move] = []
            other_walls: List[Move] = []
            p_me = state.pawns[me]
            p_opp = state.pawns[opp]

            for orientation in ("H", "V"):
                for r in range(WALL_GRID_SIZE):
                    for c in range(WALL_GRID_SIZE):
                        cuts_opp = wall_intersects_path(orientation, r, c, opp_edges)
                        if relevant_walls_only and not cuts_opp:
                            if not (
                                _is_near_pawn(r, c, p_opp, 1)
                                or _is_near_pawn(r, c, p_me, 1)
                            ):
                                continue
                        if is_valid_wall_placement(
                            state,
                            orientation,
                            r,
                            c,
                            player=me,
                            cached_path_edges=edge_sets,
                        ):
                            wm: Move = ("W", orientation, r, c)
                            if cuts_opp:
                                blocking_walls.append(wm)
                            else:
                                other_walls.append(wm)

            ordered.extend(blocking_walls)
            ordered.extend(other_walls)

    if preferred_move is not None and preferred_move in ordered:
        ordered.remove(preferred_move)
        ordered.insert(0, preferred_move)

    return ordered


def _fallback_greedy_move(state: GameState) -> Move:
    """Return a guaranteed-legal pawn move closest to the goal."""
    me = state.current_player
    pawn_moves = get_legal_pawn_moves(state, me)
    best_move = pawn_moves[0]
    best_dist = 10**9
    for mv in pawn_moves:
        state.make_move(mv)
        d = shortest_path_length(state, me)
        state.unmake_move()
        if d is not None and d < best_dist:
            best_dist = d
            best_move = mv
    return best_move


class MinimaxAgent(Agent):
    """Fixed-depth Minimax agent (Medium AI).

    Set `use_alpha_beta=True` to compare exact node counts with and without
    alpha-beta pruning on identical depths for the report experiments.
    """

    def __init__(
        self,
        depth: int = 3,
        use_alpha_beta: bool = False,
        weights: Optional[Dict[str, float]] = None,
        relevant_walls_only: bool = True,
    ) -> None:
        self.depth = depth
        self.use_alpha_beta = use_alpha_beta
        self.weights = DEFAULT_WEIGHTS if weights is None else weights
        self.relevant_walls_only = relevant_walls_only
        self.name = f"Minimax(d={depth}, ab={use_alpha_beta})"
        self._nodes = 0

    def choose_move(self, state: GameState) -> Tuple[Move, Dict[str, Any]]:
        t0 = time.perf_counter()
        self._nodes = 0
        max_player = state.current_player
        score, move = self._search(
            state, self.depth, -math.inf, math.inf, True, max_player, 0
        )
        if move is None:
            move = _fallback_greedy_move(state)
        return move, {
            "score": score,
            "nodes": self._nodes,
            "depth": self.depth,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _search(
        self,
        state: GameState,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        max_player: int,
        ply: int,
    ) -> Tuple[float, Optional[Move]]:
        self._nodes += 1
        if depth == 0 or is_game_over(state):
            return evaluate(state, max_player, self.weights, ply), None

        moves = get_ordered_moves(
            state, relevant_walls_only=self.relevant_walls_only
        )
        if not moves:
            return evaluate(state, max_player, self.weights, ply), None

        best_move: Optional[Move] = moves[0]
        if maximizing:
            best_score = -math.inf
            for mv in moves:
                state.make_move(mv)
                score, _ = self._search(
                    state, depth - 1, alpha, beta, False, max_player, ply + 1
                )
                state.unmake_move()
                if score > best_score:
                    best_score = score
                    best_move = mv
                if self.use_alpha_beta:
                    alpha = max(alpha, best_score)
                    if beta <= alpha:
                        break
            return best_score, best_move

        best_score = math.inf
        for mv in moves:
            state.make_move(mv)
            score, _ = self._search(
                state, depth - 1, alpha, beta, True, max_player, ply + 1
            )
            state.unmake_move()
            if score < best_score:
                best_score = score
                best_move = mv
            if self.use_alpha_beta:
                beta = min(beta, best_score)
                if beta <= alpha:
                    break
        return best_score, best_move


class AlphaBetaIDAgent(Agent):
    """Hard AI: Alpha-Beta pruning + move ordering + Iterative Deepening.

    Defaults to a 1.90s cutoff so Python overhead never exceeds the 2.00s limit.
    """

    name = "Hard (Alpha-Beta ID)"

    def __init__(
        self,
        time_limit: float = 1.90,
        max_depth: int = 20,
        weights: Optional[Dict[str, float]] = None,
        relevant_walls_only: bool = True,
    ) -> None:
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.weights = DEFAULT_WEIGHTS if weights is None else weights
        self.relevant_walls_only = relevant_walls_only
        self._nodes = 0
        self._deadline = 0.0

    def choose_move(self, state: GameState) -> Tuple[Move, Dict[str, Any]]:
        t0 = time.perf_counter()
        self._deadline = t0 + self.time_limit
        self._nodes = 0
        max_player = state.current_player

        # Always keep a guaranteed-legal fallback move before depth 1 finishes
        best_move = _fallback_greedy_move(state)
        best_score = evaluate(state, max_player, self.weights, 0)
        completed_depth = 0

        for depth in range(1, self.max_depth + 1):
            try:
                score, move = self._alphabeta(
                    state,
                    depth,
                    -math.inf,
                    math.inf,
                    True,
                    max_player,
                    0,
                    preferred_move=best_move,
                )
                if move is not None:
                    best_move = move
                    best_score = score
                    completed_depth = depth
                # Early exit if forced win/loss already found
                if abs(best_score) >= self.weights["terminal"] - 100:
                    break
            except _SearchTimeout:
                break

        return best_move, {
            "score": best_score,
            "nodes": self._nodes,
            "depth": completed_depth,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _alphabeta(
        self,
        state: GameState,
        depth: int,
        alpha: float,
        beta: float,
        maximizing: bool,
        max_player: int,
        ply: int,
        preferred_move: Optional[Move] = None,
    ) -> Tuple[float, Optional[Move]]:
        self._nodes += 1
        if (self._nodes & 31) == 0 and time.perf_counter() >= self._deadline:
            raise _SearchTimeout()

        if depth == 0 or is_game_over(state):
            return evaluate(state, max_player, self.weights, ply), None

        moves = get_ordered_moves(
            state,
            preferred_move=preferred_move,
            relevant_walls_only=self.relevant_walls_only,
        )
        if not moves:
            return evaluate(state, max_player, self.weights, ply), None

        best_move: Optional[Move] = moves[0]
        if maximizing:
            best_score = -math.inf
            for mv in moves:
                state.make_move(mv)
                try:
                    score, _ = self._alphabeta(
                        state, depth - 1, alpha, beta, False, max_player, ply + 1
                    )
                finally:
                    state.unmake_move()
                if score > best_score:
                    best_score = score
                    best_move = mv
                if best_score > alpha:
                    alpha = best_score
                if beta <= alpha:
                    break
            return best_score, best_move

        best_score = math.inf
        for mv in moves:
            state.make_move(mv)
            try:
                score, _ = self._alphabeta(
                    state, depth - 1, alpha, beta, True, max_player, ply + 1
                )
            finally:
                state.unmake_move()
            if score < best_score:
                best_score = score
                best_move = mv
            if best_score < beta:
                beta = best_score
            if beta <= alpha:
                break
        return best_score, best_move