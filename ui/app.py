"""Clean, zero-dependency Tkinter GUI for Quoridor (HvH and HvC).

Controls:
  - Pawn mode: click any highlighted square to move your pawn.
  - Wall mode: hover over grid intersections to preview (green=legal, red=illegal),
               press R (or right-click) to rotate H/V, and left-click to place.
  - Keyboard shortcuts:
      P = Pawn mode, W = Wall mode, H = Horizontal wall, V = Vertical wall,
      R = Rotate wall orientation, Z = Undo, N = New Game / Reset.
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk
from typing import Dict, List, Optional, Tuple

from ai import AlphaBetaIDAgent, GreedyAgent, MinimaxAgent, RandomAgent
from core import (
    BOARD_SIZE,
    WALL_GRID_SIZE,
    GameState,
    Move,
    get_legal_pawn_moves,
    get_winner,
    is_game_over,
    is_valid_wall_placement,
)

# Visual layout constants
CELL_SIZE = 56
GAP_SIZE = 10
PADDING = 28
STEP = CELL_SIZE + GAP_SIZE
BOARD_PX = BOARD_SIZE * CELL_SIZE + (BOARD_SIZE - 1) * GAP_SIZE
CANVAS_PX = BOARD_PX + 2 * PADDING

# Color palette (clean modern slate + warm wood)
BG_COLOR = "#1E242B"
PANEL_BG = "#262E37"
BOARD_BG = "#343F4B"
CELL_COLOR = "#E9DFCE"
CELL_ALT_COLOR = "#E2D6C2"
CELL_GOAL_P0 = "#D8E8EE"  # Bottom row (Player 0's destination)
CELL_GOAL_P1 = "#F2DDD7"  # Top row (Player 1's destination)
HIGHLIGHT_FILL = "#7BC47F"
HIGHLIGHT_OUTLINE = "#2E7D32"
P0_COLOR = "#2563EB"      # Blue (starts top, goes down)
P1_COLOR = "#DC2626"      # Red (starts bottom, goes up)
WALL_COLOR = "#6D4C41"
WALL_OUTLINE = "#3E2723"
WALL_OK_PREVIEW = "#43A047"
WALL_BAD_PREVIEW = "#E53935"
TEXT_COLOR = "#F1F5F9"
MUTED_TEXT = "#94A3B8"


class QuoridorGUI:
    """Interactive Tkinter application connecting core/ and ai/."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Quoridor — CSE472s Classical AI")
        self.root.configure(bg=BG_COLOR)
        self.root.resizable(False, False)

        self.state = GameState()
        self.action_mode = tk.StringVar(value="pawn")         # "pawn" | "wall"
        self.wall_orientation = tk.StringVar(value="H")       # "H" | "V"
        self.game_mode = tk.StringVar(value="HvC")            # "HvH" | "HvC"
        self.difficulty = tk.StringVar(value="Hard")          # Easy (Random/Greedy), Medium, Hard

        self.ai_thinking = False
        self.generation_id = 0  # Guards stale background AI threads after Reset/Undo
        self.hover_wall: Optional[Tuple[int, int]] = None
        self.status_var = tk.StringVar(value="Blue (P0) turn — click a highlighted square or place a wall.")
        self.ai_stats_var = tk.StringVar(value="AI stats: —")

        # A new agent is built for every AI turn, so a cancelled search that is
        # still running never shares counters or timers with the next one.
        self.agents = {
            "Easy (Random)": lambda: RandomAgent(),
            "Easy (Greedy)": lambda: GreedyAgent(),
            "Medium": lambda: MinimaxAgent(depth=3, use_alpha_beta=True),
            "Hard": lambda: AlphaBetaIDAgent(time_limit=1.90),
        }

        self._build_layout()
        self._bind_events()
        self._refresh_all()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        main_frame = tk.Frame(self.root, bg=BG_COLOR, padx=14, pady=14)
        main_frame.pack()

        # Left: board canvas
        self.canvas = tk.Canvas(
            main_frame,
            width=CANVAS_PX,
            height=CANVAS_PX,
            bg=BOARD_BG,
            highlightthickness=2,
            highlightbackground="#475569",
        )
        self.canvas.grid(row=0, column=0, padx=(0, 14), sticky="n")

        # Right: control panel
        panel = tk.Frame(main_frame, bg=PANEL_BG, width=265, padx=14, pady=14)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)

        tk.Label(
            panel, text="QUORIDOR", font=("Segoe UI", 16, "bold"),
            bg=PANEL_BG, fg=TEXT_COLOR
        ).pack(anchor="w")
        tk.Label(
            panel, text="2-Player Classical AI", font=("Segoe UI", 9),
            bg=PANEL_BG, fg=MUTED_TEXT
        ).pack(anchor="w", pady=(0, 12))

        # Game mode
        self._section_label(panel, "GAME MODE")
        mode_box = tk.Frame(panel, bg=PANEL_BG)
        mode_box.pack(fill="x", pady=(2, 8))
        for label, val in [("Human vs Human", "HvH"), ("Human vs AI", "HvC")]:
            tk.Radiobutton(
                mode_box, text=label, variable=self.game_mode, value=val,
                command=self._on_mode_change, bg=PANEL_BG, fg=TEXT_COLOR,
                selectcolor="#1E293B", activebackground=PANEL_BG,
                activeforeground=TEXT_COLOR, font=("Segoe UI", 9),
            ).pack(anchor="w")

        # AI Difficulty
        self._section_label(panel, "AI DIFFICULTY (RED / P1)")
        self.diff_combo = ttk.Combobox(
            panel, textvariable=self.difficulty,
            values=["Easy (Random)", "Easy (Greedy)", "Medium", "Hard"],
            state="readonly",
        )
        self.diff_combo.pack(fill="x", pady=(2, 10))
        self.diff_combo.bind("<<ComboboxSelected>>", lambda _: self._maybe_trigger_ai())

        # Turn & walls scoreboard
        self._section_label(panel, "PLAYERS & WALLS")
        self.p0_label = tk.Label(
            panel, text="", font=("Segoe UI", 10, "bold"),
            bg=PANEL_BG, fg="#93C5FD", anchor="w", justify="left"
        )
        self.p0_label.pack(fill="x", pady=(2, 2))
        self.p1_label = tk.Label(
            panel, text="", font=("Segoe UI", 10, "bold"),
            bg=PANEL_BG, fg="#FCA5A5", anchor="w", justify="left"
        )
        self.p1_label.pack(fill="x", pady=(0, 10))

        # Action controls
        self._section_label(panel, "ACTION")
        action_row = tk.Frame(panel, bg=PANEL_BG)
        action_row.pack(fill="x", pady=(2, 4))
        tk.Radiobutton(
            action_row, text="Move Pawn (P)", variable=self.action_mode, value="pawn",
            command=self._refresh_all, indicatoron=False, width=13,
            bg="#334155", fg=TEXT_COLOR, selectcolor="#0F766E",
            font=("Segoe UI", 9, "bold"), relief="flat", pady=5,
        ).pack(side="left", padx=(0, 4))
        tk.Radiobutton(
            action_row, text="Place Wall (W)", variable=self.action_mode, value="wall",
            command=self._refresh_all, indicatoron=False, width=13,
            bg="#334155", fg=TEXT_COLOR, selectcolor="#B45309",
            font=("Segoe UI", 9, "bold"), relief="flat", pady=5,
        ).pack(side="left")

        orient_row = tk.Frame(panel, bg=PANEL_BG)
        orient_row.pack(fill="x", pady=(2, 10))
        tk.Label(
            orient_row, text="Wall:", bg=PANEL_BG, fg=MUTED_TEXT, font=("Segoe UI", 9)
        ).pack(side="left", padx=(0, 6))
        for txt, val in [("Horiz (H)", "H"), ("Vert (V)", "V")]:
            tk.Radiobutton(
                orient_row, text=txt, variable=self.wall_orientation, value=val,
                command=lambda: (self.action_mode.set("wall"), self._refresh_all()),
                bg=PANEL_BG, fg=TEXT_COLOR, selectcolor="#1E293B",
                activebackground=PANEL_BG, activeforeground=TEXT_COLOR,
                font=("Segoe UI", 9),
            ).pack(side="left", padx=(0, 4))

        # Buttons
        btn_row = tk.Frame(panel, bg=PANEL_BG)
        btn_row.pack(fill="x", pady=(4, 10))
        tk.Button(
            btn_row, text="Undo (Z)", command=self.undo_move, width=11,
            bg="#475569", fg=TEXT_COLOR, relief="flat", font=("Segoe UI", 9, "bold"), pady=5
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            btn_row, text="Reset (N)", command=self.reset_game, width=12,
            bg="#B91C1C", fg=TEXT_COLOR, relief="flat", font=("Segoe UI", 9, "bold"), pady=5
        ).pack(side="left")

        # Status & AI stats
        self._section_label(panel, "STATUS")
        tk.Label(
            panel, textvariable=self.status_var, wraplength=230, justify="left",
            bg="#1E242B", fg=TEXT_COLOR, font=("Segoe UI", 9),
            padx=8, pady=8, anchor="nw", height=4
        ).pack(fill="x", pady=(2, 8))

        tk.Label(
            panel, textvariable=self.ai_stats_var, wraplength=230, justify="left",
            bg=PANEL_BG, fg=MUTED_TEXT, font=("Consolas", 8), anchor="w"
        ).pack(fill="x", pady=(0, 8))

        tk.Label(
            panel,
            text="Shortcuts: R or right-click rotates wall",
            bg=PANEL_BG, fg=MUTED_TEXT, font=("Segoe UI", 8, "italic"),
        ).pack(side="bottom", anchor="w")

    @staticmethod
    def _section_label(parent: tk.Widget, text: str) -> None:
        tk.Label(
            parent, text=text, font=("Segoe UI", 8, "bold"),
            bg=PANEL_BG, fg=MUTED_TEXT
        ).pack(anchor="w", pady=(4, 0))

    def _bind_events(self) -> None:
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", self._on_mouse_leave)

        self.root.bind("p", lambda _: self._set_mode("pawn"))
        self.root.bind("P", lambda _: self._set_mode("pawn"))
        self.root.bind("w", lambda _: self._set_mode("wall"))
        self.root.bind("W", lambda _: self._set_mode("wall"))
        self.root.bind("h", lambda _: self._set_wall_orient("H"))
        self.root.bind("H", lambda _: self._set_wall_orient("H"))
        self.root.bind("v", lambda _: self._set_wall_orient("V"))
        self.root.bind("V", lambda _: self._set_wall_orient("V"))
        self.root.bind("r", lambda _: self._rotate_wall())
        self.root.bind("R", lambda _: self._rotate_wall())
        self.root.bind("z", lambda _: self.undo_move())
        self.root.bind("Z", lambda _: self.undo_move())
        self.root.bind("n", lambda _: self.reset_game())
        self.root.bind("N", lambda _: self.reset_game())

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _cell_rect(r: int, c: int) -> Tuple[int, int, int, int]:
        x1 = PADDING + c * STEP
        y1 = PADDING + r * STEP
        return x1, y1, x1 + CELL_SIZE, y1 + CELL_SIZE

    @staticmethod
    def _pixel_to_cell(x: int, y: int) -> Optional[Tuple[int, int]]:
        lx, ly = x - PADDING, y - PADDING
        if lx < 0 or ly < 0 or lx >= BOARD_PX or ly >= BOARD_PX:
            return None
        c, rx = divmod(lx, STEP)
        r, ry = divmod(ly, STEP)
        if rx < CELL_SIZE and ry < CELL_SIZE and 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE:
            return int(r), int(c)
        return None

    @staticmethod
    def _pixel_to_wall_anchor(x: int, y: int) -> Optional[Tuple[int, int]]:
        """Map cursor position to nearest valid wall anchor (0..7, 0..7)."""
        lx, ly = x - PADDING, y - PADDING
        if lx < -GAP_SIZE or ly < -GAP_SIZE or lx > BOARD_PX + GAP_SIZE or ly > BOARD_PX + GAP_SIZE:
            return None
        c = round((lx - CELL_SIZE - GAP_SIZE / 2) / STEP)
        r = round((ly - CELL_SIZE - GAP_SIZE / 2) / STEP)
        c = max(0, min(WALL_GRID_SIZE - 1, int(c)))
        r = max(0, min(WALL_GRID_SIZE - 1, int(r)))
        return r, c

    @staticmethod
    def _wall_rect(orientation: str, r: int, c: int) -> Tuple[int, int, int, int]:
        if orientation == "H":
            x1 = PADDING + c * STEP
            y1 = PADDING + r * STEP + CELL_SIZE + 1
            x2 = x1 + 2 * CELL_SIZE + GAP_SIZE
            y2 = y1 + GAP_SIZE - 2
            return x1, y1, x2, y2
        # Vertical wall
        x1 = PADDING + c * STEP + CELL_SIZE + 1
        y1 = PADDING + r * STEP
        x2 = x1 + GAP_SIZE - 2
        y2 = y1 + 2 * CELL_SIZE + GAP_SIZE
        return x1, y1, x2, y2

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _refresh_all(self) -> None:
        self._draw_board()
        self._update_scoreboard()

    def _draw_board(self) -> None:
        self.canvas.delete("all")

        # Coordinate labels around board
        for i in range(BOARD_SIZE):
            cx = PADDING + i * STEP + CELL_SIZE / 2
            cy = PADDING + i * STEP + CELL_SIZE / 2
            self.canvas.create_text(cx, PADDING / 2, text=str(i), fill=MUTED_TEXT, font=("Segoe UI", 8))
            self.canvas.create_text(PADDING / 2, cy, text=str(i), fill=MUTED_TEXT, font=("Segoe UI", 8))

        # Legal pawn moves highlight (only when a human can act)
        legal_targets = set()
        if (
            not is_game_over(self.state)
            and not self.ai_thinking
            and self.action_mode.get() == "pawn"
            and self._is_human_turn()
        ):
            for mv in get_legal_pawn_moves(self.state):
                legal_targets.add((mv[1], mv[2]))

        # Cells
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x1, y1, x2, y2 = self._cell_rect(r, c)
                if (r, c) in legal_targets:
                    fill, outline, width = HIGHLIGHT_FILL, HIGHLIGHT_OUTLINE, 2
                elif r == self.state.goal_rows[0]:
                    fill, outline, width = CELL_GOAL_P0, "#94A3B8", 1
                elif r == self.state.goal_rows[1]:
                    fill, outline, width = CELL_GOAL_P1, "#94A3B8", 1
                else:
                    fill = CELL_COLOR if (r + c) % 2 == 0 else CELL_ALT_COLOR
                    outline, width = "#B8AE9E", 1

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline=outline, width=width)

        # Placed walls
        for r in range(WALL_GRID_SIZE):
            for c in range(WALL_GRID_SIZE):
                if self.state.h_walls[r][c]:
                    self.canvas.create_rectangle(
                        *self._wall_rect("H", r, c),
                        fill=WALL_COLOR, outline=WALL_OUTLINE, width=1,
                    )
                if self.state.v_walls[r][c]:
                    self.canvas.create_rectangle(
                        *self._wall_rect("V", r, c),
                        fill=WALL_COLOR, outline=WALL_OUTLINE, width=1,
                    )

        # Live wall preview on hover
        if (
            not is_game_over(self.state)
            and not self.ai_thinking
            and self.action_mode.get() == "wall"
            and self._is_human_turn()
            and self.hover_wall is not None
        ):
            wr, wc = self.hover_wall
            orient = self.wall_orientation.get()
            valid = is_valid_wall_placement(self.state, orient, wr, wc)
            color = WALL_OK_PREVIEW if valid else WALL_BAD_PREVIEW
            self.canvas.create_rectangle(
                *self._wall_rect(orient, wr, wc),
                fill=color, outline="#FFFFFF", width=1, stipple="gray50",
            )

        # Pawns
        for idx, (r, c) in enumerate(self.state.pawns):
            x1, y1, x2, y2 = self._cell_rect(r, c)
            pad = 9
            color = P0_COLOR if idx == 0 else P1_COLOR
            ring = "#FFFFFF" if idx == self.state.current_player and not is_game_over(self.state) else "#1E293B"
            self.canvas.create_oval(
                x1 + pad, y1 + pad, x2 - pad, y2 - pad,
                fill=color, outline=ring, width=3,
            )
            self.canvas.create_text(
                (x1 + x2) / 2, (y1 + y2) / 2,
                text="P0" if idx == 0 else "P1",
                fill="#FFFFFF", font=("Segoe UI", 10, "bold"),
            )

    def _update_scoreboard(self) -> None:
        turn = self.state.current_player
        p0_tag = " ◀" if turn == 0 and not is_game_over(self.state) else ""
        p1_tag = " ◀" if turn == 1 and not is_game_over(self.state) else ""
        p1_name = "AI" if self.game_mode.get() == "HvC" else "Human"

        self.p0_label.config(text=f"Blue (P0) — Walls: {self.state.walls_left[0]}{p0_tag}")
        self.p1_label.config(text=f"Red (P1, {p1_name}) — Walls: {self.state.walls_left[1]}{p1_tag}")

        state_str = "disabled" if self.game_mode.get() == "HvH" else "readonly"
        self.diff_combo.config(state=state_str)

    # ------------------------------------------------------------------
    # Input handlers & game logic
    # ------------------------------------------------------------------
    def _is_human_turn(self) -> bool:
        return self.game_mode.get() == "HvH" or self.state.current_player == 0

    def _player_name(self, player: int) -> str:
        if player == 0:
            return "Blue (P0)"
        return "Red (P1 / AI)" if self.game_mode.get() == "HvC" else "Red (P1)"

    def _set_mode(self, mode: str) -> None:
        self.action_mode.set(mode)
        self._refresh_all()

    def _set_wall_orient(self, orient: str) -> None:
        self.wall_orientation.set(orient)
        self.action_mode.set("wall")
        self._refresh_all()

    def _rotate_wall(self) -> None:
        self.wall_orientation.set("V" if self.wall_orientation.get() == "H" else "H")
        self.action_mode.set("wall")
        self._refresh_all()

    def _on_mode_change(self) -> None:
        # Cancel any search started under the previous mode
        self.generation_id += 1
        self.ai_thinking = False
        self._refresh_all()
        self._maybe_trigger_ai()

    def _on_right_click(self, _event: tk.Event) -> None:
        self._rotate_wall()

    def _on_mouse_move(self, event: tk.Event) -> None:
        if self.action_mode.get() != "wall":
            return
        anchor = self._pixel_to_wall_anchor(event.x, event.y)
        if anchor != self.hover_wall:
            self.hover_wall = anchor
            self._draw_board()

    def _on_mouse_leave(self, _event: tk.Event) -> None:
        if self.hover_wall is not None:
            self.hover_wall = None
            self._draw_board()

    def _on_left_click(self, event: tk.Event) -> None:
        if is_game_over(self.state) or self.ai_thinking or not self._is_human_turn():
            return

        if self.action_mode.get() == "pawn":
            cell = self._pixel_to_cell(event.x, event.y)
            if cell is None:
                return
            move: Move = ("M", cell[0], cell[1])
            if move not in get_legal_pawn_moves(self.state):
                self.status_var.set(f"Invalid move to {cell}. Click a green highlighted square.")
                return
            self._apply_move(move)
        else:
            anchor = self._pixel_to_wall_anchor(event.x, event.y)
            if anchor is None:
                return
            orient = self.wall_orientation.get()
            wr, wc = anchor
            if self.state.walls_left[self.state.current_player] <= 0:
                self.status_var.set("No walls remaining! Switch to Move Pawn (P).")
                return
            if not is_valid_wall_placement(self.state, orient, wr, wc):
                self.status_var.set(
                    f"Illegal {orient} wall at ({wr}, {wc}): overlaps, crosses, or blocks a player's path."
                )
                return
            self._apply_move(("W", orient, wr, wc))

    def _apply_move(self, move: Move) -> None:
        mover = self.state.current_player
        self.state.make_move(move)
        self.hover_wall = None

        winner = get_winner(self.state)
        if winner is not None:
            self.status_var.set(f"{self._player_name(winner)} wins! Press Reset (N) to play again.")
            self._refresh_all()
            return

        next_name = self._player_name(self.state.current_player)
        if move[0] == "M":
            self.status_var.set(f"{self._player_name(mover)} moved to ({move[1]}, {move[2]}). {next_name}'s turn.")
        else:
            self.status_var.set(
                f"{self._player_name(mover)} placed {move[1]} wall at ({move[2]}, {move[3]}). {next_name}'s turn."
            )

        self._refresh_all()
        self._maybe_trigger_ai()

    # ------------------------------------------------------------------
    # Background AI execution (keeps window responsive)
    # ------------------------------------------------------------------
    def _maybe_trigger_ai(self) -> None:
        if (
            self.game_mode.get() != "HvC"
            or self.state.current_player != 1
            or is_game_over(self.state)
            or self.ai_thinking
        ):
            return

        self.ai_thinking = True
        gen_id = self.generation_id
        diff_label = self.difficulty.get()
        agent = self.agents[diff_label]()
        state_copy = self.state.clone()

        self.status_var.set(f"Red (AI — {diff_label}) is thinking...")
        self._refresh_all()

        def worker() -> None:
            move, stats = agent.choose_move(state_copy)
            self.root.after(0, lambda: self._on_ai_done(gen_id, move, stats))

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_done(self, gen_id: int, move: Move, stats: Dict) -> None:
        if gen_id != self.generation_id:
            return  # Game was reset or undone while AI was thinking
        self.ai_thinking = False

        depth = stats.get("depth", "—")
        nodes = stats.get("nodes", 0)
        elapsed = stats.get("elapsed_ms", 0.0) / 1000.0
        self.ai_stats_var.set(
            f"Last AI move: {move}\nDepth: {depth} | Nodes: {nodes:,} | {elapsed:.2f}s"
        )
        self._apply_move(move)

    # ------------------------------------------------------------------
    # Undo & Reset
    # ------------------------------------------------------------------
    def undo_move(self) -> None:
        if self.state.move_count() == 0:
            return
        self.generation_id += 1
        self.ai_thinking = False

        # In HvC, undo both AI move and preceding human move if possible
        if self.game_mode.get() == "HvC" and self.state.current_player == 0 and self.state.move_count() >= 2:
            self.state.unmake_move()
            self.state.unmake_move()
        else:
            self.state.unmake_move()

        self.status_var.set(f"Undid last move. {self._player_name(self.state.current_player)}'s turn.")
        self._refresh_all()

    def reset_game(self) -> None:
        self.generation_id += 1
        self.ai_thinking = False
        self.hover_wall = None
        self.state = GameState()
        self.action_mode.set("pawn")
        self.ai_stats_var.set("AI stats: —")
        self.status_var.set("New game! Blue (P0) turn — click a highlighted square or place a wall.")
        self._refresh_all()