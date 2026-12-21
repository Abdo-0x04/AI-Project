"""Complete Quoridor rules: pawn moves, jumping, wall legality, and win checks."""

from __future__ import annotations

from typing import List, Optional, Tuple

from .pathfinding import (
    has_path,
    path_to_edges,
    shortest_path,
    wall_intersects_path,
)
from .state import BOARD_SIZE, WALL_GRID_SIZE, GameState, Move, PawnMove, WallMove

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def get_winner(state: GameState) -> Optional[int]:
    """Return winning player index (0 or 1), or None if the game is ongoing."""
    if state.pawns[0][0] == state.goal_rows[0]:
        return 0
    if state.pawns[1][0] == state.goal_rows[1]:
        return 1
    return None


def is_game_over(state: GameState) -> bool:
    """Return True if either player has reached their opposite baseline."""
    return get_winner(state) is not None


def get_legal_pawn_moves(
    state: GameState, player: Optional[int] = None
) -> List[PawnMove]:
    """Return all legal pawn moves for `player`, including straight & diagonal jumps."""
    p = state.current_player if player is None else player
    r, c = state.pawns[p]
    opp = state.pawns[1 - p]
    is_blocked = state.is_blocked
    moves: List[PawnMove] = []

    for dr, dc in _DIRS:
        nr, nc = r + dr, c + dc
        if not (0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE):
            continue
        if is_blocked(r, c, nr, nc):
            continue

        if (nr, nc) != opp:
            moves.append(("M", nr, nc))
            continue

        # Opponent is adjacent: attempt straight jump first
        jr, jc = nr + dr, nc + dc
        if (
            0 <= jr < BOARD_SIZE
            and 0 <= jc < BOARD_SIZE
            and not is_blocked(nr, nc, jr, jc)
        ):
            moves.append(("M", jr, jc))
        else:
            # Straight jump blocked by wall or edge -> diagonal sidesteps allowed
            side_dirs = ((0, -1), (0, 1)) if dr != 0 else ((-1, 0), (1, 0))
            for pr, pc in side_dirs:
                sr, sc = nr + pr, nc + pc
                if (
                    0 <= sr < BOARD_SIZE
                    and 0 <= sc < BOARD_SIZE
                    and not is_blocked(nr, nc, sr, sc)
                ):
                    moves.append(("M", sr, sc))

    return moves


def _wall_geometry_valid(state: GameState, orientation: str, r: int, c: int) -> bool:
    """Check bounds, overlaps, and crossings without running BFS."""
    if not (0 <= r < WALL_GRID_SIZE and 0 <= c < WALL_GRID_SIZE):
        return False

    if orientation == "H":
        if state.h_walls[r][c] or state.v_walls[r][c]:
            return False
        if c > 0 and state.h_walls[r][c - 1]:
            return False
        if c < WALL_GRID_SIZE - 1 and state.h_walls[r][c + 1]:
            return False
        return True

    if orientation == "V":
        if state.v_walls[r][c] or state.h_walls[r][c]:
            return False
        if r > 0 and state.v_walls[r - 1][c]:
            return False
        if r < WALL_GRID_SIZE - 1 and state.v_walls[r + 1][c]:
            return False
        return True

    return False


def is_valid_wall_placement(
    state: GameState,
    orientation: str,
    r: int,
    c: int,
    player: Optional[int] = None,
    cached_path_edges: Optional[Tuple[set, set]] = None,
) -> bool:
    """Check full legality of placing a wall, including the BFS path rule."""
    p = state.current_player if player is None else player
    if state.walls_left[p] <= 0:
        return False

    if not _wall_geometry_valid(state, orientation, r, c):
        return False

    # Check which players' cached shortest paths this wall actually cuts
    need_p0 = (
        True
        if cached_path_edges is None
        else wall_intersects_path(orientation, r, c, cached_path_edges[0])
    )
    need_p1 = (
        True
        if cached_path_edges is None
        else wall_intersects_path(orientation, r, c, cached_path_edges[1])
    )

    if not need_p0 and not need_p1:
        return True

    state.place_wall_raw(orientation, r, c)
    try:
        if need_p0 and not has_path(state, 0):
            return False
        if need_p1 and not has_path(state, 1):
            return False
        return True
    finally:
        state.remove_wall_raw(orientation, r, c)


def get_legal_wall_moves(
    state: GameState,
    player: Optional[int] = None,
    cached_paths: Optional[Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]] = None,
) -> List[WallMove]:
    """Return all legal wall placements for `player`.

    Uses the exact cached-path shortcut to skip redundant BFS calls whenever a
    candidate wall does not intersect a player's current shortest path.
    """
    p = state.current_player if player is None else player
    if state.walls_left[p] <= 0:
        return []

    if cached_paths is None:
        p0_path = shortest_path(state, 0)
        p1_path = shortest_path(state, 1)
        if p0_path is None or p1_path is None:
            return []
        edge_sets = (path_to_edges(p0_path), path_to_edges(p1_path))
    else:
        edge_sets = (path_to_edges(cached_paths[0]), path_to_edges(cached_paths[1]))

    moves: List[WallMove] = []
    for orientation in ("H", "V"):
        for r in range(WALL_GRID_SIZE):
            for c in range(WALL_GRID_SIZE):
                if is_valid_wall_placement(
                    state, orientation, r, c, player=p, cached_path_edges=edge_sets
                ):
                    moves.append(("W", orientation, r, c))
    return moves


def get_legal_moves(state: GameState, player: Optional[int] = None) -> List[Move]:
    """Return all legal moves (pawn moves followed by legal wall placements)."""
    if is_game_over(state):
        return []
    moves: List[Move] = list(get_legal_pawn_moves(state, player))
    moves.extend(get_legal_wall_moves(state, player))
    return moves


def is_legal_move(state: GameState, move: Move) -> bool:
    """Validate a single move against all Quoridor rules."""
    if is_game_over(state):
        return False

    if move[0] == "M" and len(move) == 3:
        return move in get_legal_pawn_moves(state)

    if move[0] == "W" and len(move) == 4:
        _, orientation, r, c = move
        return is_valid_wall_placement(state, orientation, r, c)

    return False