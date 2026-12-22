from __future__ import annotations

from typing import Dict, Optional

from core import GameState, get_legal_pawn_moves, get_winner, shortest_path_length

DEFAULT_WEIGHTS: Dict[str, float] = {
    "path": 10.0,      # Race progress: d_opp - d_me
    "walls": 5.5,      # Wall discipline: avoids dumping walls for weak +1 shuffles
    "tempo": 3.0,      # Side-to-move bonus: reduces odd/even depth parity swings
    "center": 0.25,    # Mild tie-breaker preferring central columns over side edges
    "mobility": 0.2,   # Very soft tie-breaker favoring open squares
    "terminal": 10000.0,
}


def evaluate(
    state: GameState,
    max_player: int,
    weights: Optional[Dict[str, float]] = None,
    ply: int = 0,
) -> float:
    """Score `state` from `max_player`'s perspective (higher is better)."""
    w = DEFAULT_WEIGHTS if weights is None else weights
    winner = get_winner(state)
    if winner is not None:
        return (w["terminal"] - ply) if winner == max_player else (-w["terminal"] + ply)

    opp = 1 - max_player
    d_me = shortest_path_length(state, max_player)
    d_opp = shortest_path_length(state, opp)
    if d_me is None or d_opp is None:
        return 0.0

    score = w["path"] * (d_opp - d_me)

    # Wall value with slight urgency boost when the opponent is almost at the goal
    wall_diff = state.walls_left[max_player] - state.walls_left[opp]
    score += w["walls"] * wall_diff

    # Side-to-move tempo adjustment eliminates odd/even horizon jitter
    if w.get("tempo", 0.0) != 0.0:
        score += w["tempo"] if state.current_player == max_player else -w["tempo"]

    # Center preference (avoid getting trapped on columns 0 or 8)
    c_w = w.get("center", 0.0)
    if c_w != 0.0:
        my_c = state.pawns[max_player][1]
        opp_c = state.pawns[opp][1]
        score += c_w * ((4 - abs(my_c - 4)) - (4 - abs(opp_c - 4)))

    # Optional light mobility tie-breaker
    m_w = w.get("mobility", 0.0)
    if m_w != 0.0:
        m_me = len(get_legal_pawn_moves(state, max_player))
        m_opp = len(get_legal_pawn_moves(state, opp))
        score += m_w * (m_me - m_opp)

    return score