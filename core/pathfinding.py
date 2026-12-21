from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

from .state import BOARD_SIZE, GameState

Coord = Tuple[int, int]
_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def shortest_path(state: GameState, player: int) -> Optional[List[Coord]]:
    """Return a shortest path from player's pawn to their goal row using A*.

    Uses vertical Manhattan distance h(r, c) = |r - goal_row|, which is admissible
    and consistent on a unit-cost grid where any column on goal_row wins.
    Returns None if no valid path exists.
    """
    start = state.pawns[player]
    goal_row = state.goal_rows[player]

    if start[0] == goal_row:
        return [start]

    open_heap: List[Tuple[int, int, int, int]] = [(abs(start[0] - goal_row), 0, start[0], start[1])]
    g_scores: Dict[Coord, int] = {start: 0}
    parent: Dict[Coord, Optional[Coord]] = {start: None}
    is_blocked = state.is_blocked

    while open_heap:
        _, g, r, c = heapq.heappop(open_heap)
        if g > g_scores.get((r, c), 10**9):
            continue

        if r == goal_row:
            path: List[Coord] = []
            cur: Optional[Coord] = (r, c)
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path

        next_g = g + 1
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and not is_blocked(r, c, nr, nc):
                nxt = (nr, nc)
                if next_g < g_scores.get(nxt, 10**9):
                    g_scores[nxt] = next_g
                    parent[nxt] = (r, c)
                    heapq.heappush(open_heap, (next_g + abs(nr - goal_row), next_g, nr, nc))

    return None


def shortest_path_length(state: GameState, player: int) -> Optional[int]:
    """Return shortest-path distance in steps for `player` using A*, or None if blocked."""
    start = state.pawns[player]
    goal_row = state.goal_rows[player]

    if start[0] == goal_row:
        return 0

    open_heap: List[Tuple[int, int, int, int]] = [(abs(start[0] - goal_row), 0, start[0], start[1])]
    g_scores = [10**9] * (BOARD_SIZE * BOARD_SIZE)
    g_scores[start[0] * BOARD_SIZE + start[1]] = 0
    is_blocked = state.is_blocked

    while open_heap:
        _, g, r, c = heapq.heappop(open_heap)
        if g > g_scores[r * BOARD_SIZE + c]:
            continue

        if r == goal_row:
            return g

        next_g = g + 1
        for dr, dc in _DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and not is_blocked(r, c, nr, nc):
                idx = nr * BOARD_SIZE + nc
                if next_g < g_scores[idx]:
                    g_scores[idx] = next_g
                    heapq.heappush(open_heap, (next_g + abs(nr - goal_row), next_g, nr, nc))

    return None


def has_path(state: GameState, player: int) -> bool:
    """Return True if `player` can reach their goal row."""
    return shortest_path_length(state, player) is not None


def path_to_edges(path: List[Coord]) -> set[Tuple[Coord, Coord]]:
    """Convert consecutive path coordinates into normalized undirected edges."""
    edges: set[Tuple[Coord, Coord]] = set()
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        edges.add((a, b) if a < b else (b, a))
    return edges


def wall_intersects_path(
    orientation: str, r: int, c: int, path_edges: set[Tuple[Coord, Coord]]
) -> bool:
    """Return True if placing this wall cuts either edge on `path_edges`."""
    if orientation == "H":
        e1 = ((r, c), (r + 1, c))
        e2 = ((r, c + 1), (r + 1, c + 1))
    elif orientation == "V":
        e1 = ((r, c), (r, c + 1))
        e2 = ((r + 1, c), (r + 1, c + 1))
    else:
        raise ValueError(f"Invalid wall orientation: {orientation}")
    return (e1 in path_edges) or (e2 in path_edges)