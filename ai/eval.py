"""Hand-designed Quoridor evaluation function with configurable weights."""

from __future__ import annotations

from typing import Dict, Optional

from core import GameState, get_legal_pawn_moves, get_winner, shortest_path_length

DEFAULT_WEIGHTS: Dict[str, float] = {
    "path": 10.0,      # Race progress: opponent_dist - my_dist
    "walls": 2.0,      # Resource edge: my_walls - opp_walls
    "mobility": 0.5,   # Soft tie-breaker: my_pawn_moves - opp_pawn_moves
    "terminal": 10000.0,
}


def evaluate(
    state: GameState,
    max_player: int,
    weights: Optional[Dict[str, float]] = None,
    ply: int = 0,
) -> float:
    """Score `state` from `max_player`'s perspective (higher is better).

    Features:
      - path:     (d_opp - d_me) using A* shortest-path length
      - walls:    (w_me - w_opp) remaining wall advantage
      - mobility: (m_me - m_opp) legal pawn move count
      - terminal: huge bonus/penalty for wins/losses (prefers faster wins)
    """
    w = DEFAULT_WEIGHTS if weights is None else weights
    winner = get_winner(state)
    if winner is not None:
        if winner == max_player:
            return w["terminal"] - ply
        return -w["terminal"] + ply

    opp = 1 - max_player
    d_me = shortest_path_length(state, max_player)
    d_opp = shortest_path_length(state, opp)
    if d_me is None or d_opp is None:
        return 0.0

    path_diff = d_opp - d_me
    wall_diff = state.walls_left[max_player] - state.walls_left[opp]

    score = w["path"] * path_diff + w["walls"] * wall_diff

    if w.get("mobility", 0.0) != 0.0:
        m_me = len(get_legal_pawn_moves(state, max_player))
        m_opp = len(get_legal_pawn_moves(state, opp))
        score += w["mobility"] * (m_me - m_opp)

    return score