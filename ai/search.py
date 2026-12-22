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

# Transposition table bound flags
_TT_EXACT = 0
_TT_LOWER = 1
_TT_UPPER = 2


class _SearchTimeout(Exception):
    """Raised internally when the iterative-deepening deadline is reached."""


def _state_key(state: GameState) -> Tuple[int, int, int, int, int, int, int, int, int]:
    """Fast, exact hashable key for a Quoridor position using 64-bit wall bitmasks."""
    h_mask = 0
    v_mask = 0
    h_walls = state.h_walls
    v_walls = state.v_walls
    bit = 1
    for r in range(WALL_GRID_SIZE):
        hr = h_walls[r]
        vr = v_walls[r]
        for c in range(WALL_GRID_SIZE):
            if hr[c]:
                h_mask |= bit
            if vr[c]:
                v_mask |= bit
            bit <<= 1
    p0, p1 = state.pawns
    return (
        p0[0], p0[1],
        p1[0], p1[1],
        state.walls_left[0], state.walls_left[1],
        state.current_player,
        h_mask, v_mask,
    )


def _is_near_pawn(wr: int, wc: int, pawn: Tuple[int, int], radius: int = 1) -> bool:
    return abs(wr - pawn[0]) <= radius and abs(wc - pawn[1]) <= radius


def get_ordered_moves(
    state: GameState,
    preferred_move: Optional[Move] = None,
    killer_moves: Optional[List[Move]] = None,
    relevant_walls_only: bool = True,
) -> List[Move]:
    """Generate and order legal moves to maximize alpha-beta cutoffs.

    Priority:
      1. `preferred_move` (TT best move or previous ID iteration's PV move)
      2. `killer_moves` at this ply (if legal here)
      3. Pawn moves sorted by shortest remaining A* distance to goal
      4. Candidate walls cutting opponent's shortest path, sorted nearest to opponent pawn
      5. Other nearby legal walls (or all legal walls if `relevant_walls_only=False`)
    """
    me = state.current_player
    opp = 1 - me
    pawn_moves = get_legal_pawn_moves(state, me)

    scored_pawns: List[Tuple[int, Move]] = []
    for mv in pawn_moves:
        state.make_move(mv)
        d = shortest_path_length(state, me)
        state.unmake_move()
        scored_pawns.append((d if d is not None else 999, mv))
    scored_pawns.sort(key=lambda x: x[0])
    ordered: List[Move] = [mv for _, mv in scored_pawns]

    if state.walls_left[me] > 0:
        p0_path = shortest_path(state, 0)
        p1_path = shortest_path(state, 1)
        if p0_path is not None and p1_path is not None:
            e0 = path_to_edges(p0_path)
            e1 = path_to_edges(p1_path)
            opp_edges = e1 if me == 0 else e0
            edge_sets = (e0, e1)

            blocking_walls: List[Tuple[int, Move]] = []
            other_walls: List[Move] = []
            p_me = state.pawns[me]
            p_opp = state.pawns[opp]
            or_, oc = p_opp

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
                                dist_to_opp = abs(r - or_) + abs(c - oc)
                                blocking_walls.append((dist_to_opp, wm))
                            else:
                                other_walls.append(wm)

            blocking_walls.sort(key=lambda x: x[0])
            ordered.extend(wm for _, wm in blocking_walls)
            ordered.extend(other_walls)

    # Promote killer moves (in reverse so index 0 ends up highest)
    if killer_moves:
        for km in reversed(killer_moves):
            if km in ordered:
                ordered.remove(km)
                ordered.insert(0, km)

    # Promote TT / PV move to absolute front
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
    """Fixed-depth Minimax agent (Medium AI), with optional alpha-beta toggle."""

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
                try:
                    score, _ = self._search(
                        state, depth - 1, alpha, beta, False, max_player, ply + 1
                    )
                finally:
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
            try:
                score, _ = self._search(
                    state, depth - 1, alpha, beta, True, max_player, ply + 1
                )
            finally:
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
    """Tournament-grade Hard AI: Alpha-Beta + Transposition Table + Killer Moves + ID.

    Defaults to a 1.90s cutoff so Python overhead stays safely inside the 2.00s limit.
    """

    name = "Hard (AB + TT + ID)"

    def __init__(
        self,
        time_limit: float = 1.90,
        max_depth: int = 24,
        weights: Optional[Dict[str, float]] = None,
        relevant_walls_only: bool = True,
        use_tt: bool = True,
    ) -> None:
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.weights = DEFAULT_WEIGHTS if weights is None else weights
        self.relevant_walls_only = relevant_walls_only
        self.use_tt = use_tt
        self._nodes = 0
        self._tt_hits = 0
        self._deadline = 0.0
        self._tt: Dict[Tuple, Tuple[int, float, int, Optional[Move]]] = {}
        self._killers: List[List[Move]] = []

    def choose_move(self, state: GameState) -> Tuple[Move, Dict[str, Any]]:
        t0 = time.perf_counter()
        self._deadline = t0 + self.time_limit
        self._nodes = 0
        self._tt_hits = 0
        self._tt.clear()
        self._killers = [[] for _ in range(self.max_depth + 2)]
        max_player = state.current_player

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
                if abs(best_score) >= self.weights["terminal"] - 100:
                    break
            except _SearchTimeout:
                break

        return best_move, {
            "score": best_score,
            "nodes": self._nodes,
            "tt_hits": self._tt_hits,
            "depth": completed_depth,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def _record_killer(self, ply: int, move: Move) -> None:
        if ply >= len(self._killers):
            return
        ks = self._killers[ply]
        if move in ks:
            return
        ks.insert(0, move)
        if len(ks) > 2:
            ks.pop()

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

        alpha_orig = alpha
        beta_orig = beta
        tt_move: Optional[Move] = None
        key: Optional[Tuple] = None

        if self.use_tt:
            key = _state_key(state)
            entry = self._tt.get(key)
            if entry is not None:
                entry_depth, entry_score, entry_flag, tt_move = entry
                if entry_depth >= depth:
                    self._tt_hits += 1
                    if entry_flag == _TT_EXACT:
                        return entry_score, tt_move
                    if entry_flag == _TT_LOWER:
                        alpha = max(alpha, entry_score)
                    elif entry_flag == _TT_UPPER:
                        beta = min(beta, entry_score)
                    if alpha >= beta:
                        return entry_score, tt_move

        if depth == 0 or is_game_over(state):
            return evaluate(state, max_player, self.weights, ply), None

        killers = self._killers[ply] if ply < len(self._killers) else None
        first_move = preferred_move if preferred_move is not None else tt_move
        moves = get_ordered_moves(
            state,
            preferred_move=first_move,
            killer_moves=killers,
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
                    self._record_killer(ply, mv)
                    break
        else:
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
                    self._record_killer(ply, mv)
                    break

        if self.use_tt and key is not None:
            if best_score <= alpha_orig:
                flag = _TT_UPPER
            elif best_score >= beta_orig:
                flag = _TT_LOWER
            else:
                flag = _TT_EXACT
            self._tt[key] = (depth, best_score, flag, best_move)

        return best_score, best_move