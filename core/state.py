"""Fast, mutable Quoridor game state with O(1) make/unmake support."""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

BOARD_SIZE = 9
WALL_GRID_SIZE = BOARD_SIZE - 1  # 8x8 possible wall anchor intersections
WALLS_PER_PLAYER = 10

# Lightweight move tuples for minimal overhead during AI search:
#   Pawn move:      ("M", row, col)
#   Wall placement: ("W", "H" | "V", row, col)
PawnMove = Tuple[str, int, int]
WallMove = Tuple[str, str, int, int]
Move = Union[PawnMove, WallMove]


class GameState:
    """Represents a standard 2-player Quoridor board state.

    Coordinates are (row, col) with 0 <= row, col < 9:
      - Player 0 starts at (0, 4) and wins by reaching row 8.
      - Player 1 starts at (8, 4) and wins by reaching row 0.

    Walls are stored in two 8x8 boolean grids anchored at intersection (r, c):
      - h_walls[r][c] blocks (r, c) <-> (r+1, c) and (r, c+1) <-> (r+1, c+1).
      - v_walls[r][c] blocks (r, c) <-> (r, c+1) and (r+1, c) <-> (r+1, c+1).
    """

    def __init__(self) -> None:
        self.pawns: List[Tuple[int, int]] = [(0, 4), (8, 4)]
        self.goal_rows: Tuple[int, int] = (BOARD_SIZE - 1, 0)
        self.walls_left: List[int] = [WALLS_PER_PLAYER, WALLS_PER_PLAYER]
        self.current_player: int = 0

        self.h_walls: List[List[bool]] = [
            [False] * WALL_GRID_SIZE for _ in range(WALL_GRID_SIZE)
        ]
        self.v_walls: List[List[bool]] = [
            [False] * WALL_GRID_SIZE for _ in range(WALL_GRID_SIZE)
        ]

        # Undo stack storing (move, previous_pawn_pos_or_None)
        self._history: List[Tuple[Move, Optional[Tuple[int, int]]]] = []

    def clone(self) -> "GameState":
        """Create a fast shallow-structured copy (use make/unmake inside search)."""
        new_state = GameState.__new__(GameState)
        new_state.pawns = [self.pawns[0], self.pawns[1]]
        new_state.goal_rows = self.goal_rows
        new_state.walls_left = [self.walls_left[0], self.walls_left[1]]
        new_state.current_player = self.current_player
        new_state.h_walls = [row[:] for row in self.h_walls]
        new_state.v_walls = [row[:] for row in self.v_walls]
        new_state._history = self._history[:]
        return new_state

    def is_blocked(self, r1: int, c1: int, r2: int, c2: int) -> bool:
        """Return True if a wall blocks the step between two adjacent squares."""
        if r2 == r1 + 1 and c2 == c1:  # Moving down
            return (c1 < WALL_GRID_SIZE and self.h_walls[r1][c1]) or (
                c1 > 0 and self.h_walls[r1][c1 - 1]
            )
        if r2 == r1 - 1 and c2 == c1:  # Moving up
            return (c2 < WALL_GRID_SIZE and self.h_walls[r2][c2]) or (
                c2 > 0 and self.h_walls[r2][c2 - 1]
            )
        if c2 == c1 + 1 and r2 == r1:  # Moving right
            return (r1 < WALL_GRID_SIZE and self.v_walls[r1][c1]) or (
                r1 > 0 and self.v_walls[r1 - 1][c1]
            )
        if c2 == c1 - 1 and r2 == r1:  # Moving left
            return (r2 < WALL_GRID_SIZE and self.v_walls[r2][c2]) or (
                r2 > 0 and self.v_walls[r2 - 1][c2]
            )
        raise ValueError(f"Squares {(r1, c1)} and {(r2, c2)} are not orthogonally adjacent")

    def place_wall_raw(self, orientation: str, r: int, c: int) -> None:
        """Set a wall bit directly (no legality check)."""
        if orientation == "H":
            self.h_walls[r][c] = True
        elif orientation == "V":
            self.v_walls[r][c] = True
        else:
            raise ValueError(f"Invalid wall orientation: {orientation}")

    def remove_wall_raw(self, orientation: str, r: int, c: int) -> None:
        """Clear a wall bit directly."""
        if orientation == "H":
            self.h_walls[r][c] = False
        elif orientation == "V":
            self.v_walls[r][c] = False
        else:
            raise ValueError(f"Invalid wall orientation: {orientation}")

    def make_move(self, move: Move) -> None:
        """Apply a legal move in-place and advance the turn."""
        if move[0] == "M":
            _, nr, nc = move
            prev_pos = self.pawns[self.current_player]
            self.pawns[self.current_player] = (nr, nc)
            self._history.append((move, prev_pos))
        elif move[0] == "W":
            _, orientation, r, c = move
            self.place_wall_raw(orientation, r, c)
            self.walls_left[self.current_player] -= 1
            self._history.append((move, None))
        else:
            raise ValueError(f"Unknown move type: {move}")

        self.current_player ^= 1

    def unmake_move(self) -> Move:
        """Revert the most recent move in-place and return it."""
        if not self._history:
            raise IndexError("No moves to unmake")

        move, prev_pos = self._history.pop()
        self.current_player ^= 1

        if move[0] == "M":
            assert prev_pos is not None
            self.pawns[self.current_player] = prev_pos
        else:
            _, orientation, r, c = move
            self.remove_wall_raw(orientation, r, c)
            self.walls_left[self.current_player] += 1

        return move

    def move_count(self) -> int:
        """Return total plies played so far."""
        return len(self._history)

    def render_ascii(self) -> str:
        """Render a simple terminal representation for debugging."""
        lines: List[str] = []
        p0, p1 = self.pawns
        header = "    " + "   ".join(str(c) for c in range(BOARD_SIZE))
        lines.append(header)

        for r in range(BOARD_SIZE):
            row_parts = [f"{r}  "]
            for c in range(BOARD_SIZE):
                if (r, c) == p0:
                    cell = "0"
                elif (r, c) == p1:
                    cell = "1"
                else:
                    cell = "."
                row_parts.append(f" {cell} ")
                if c < WALL_GRID_SIZE:
                    sep = "|" if self.is_blocked(r, c, r, c + 1) else " "
                    row_parts.append(sep)
            lines.append("".join(row_parts))

            if r < WALL_GRID_SIZE:
                wall_parts = ["   "]
                for c in range(BOARD_SIZE):
                    bar = "---" if self.is_blocked(r, c, r + 1, c) else "   "
                    wall_parts.append(bar)
                    if c < WALL_GRID_SIZE:
                        wall_parts.append("+")
                lines.append("".join(wall_parts))

        lines.append(
            f"Turn: P{self.current_player} | Walls left: P0={self.walls_left[0]}, P1={self.walls_left[1]}"
        )
        return "\n".join(lines)