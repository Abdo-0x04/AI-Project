# Quoridor — Classical AI (CSE472s Fall 2026)

A complete two-player desktop implementation of **Quoridor** built with Python and Tkinter, featuring **Human vs Human** and **Human vs Computer** modes across three classical AI difficulty levels (`Easy`, `Medium`, `Hard`), an A\* shortest-path engine, and an automated benchmarking suite.

---

## Demo Video

* **Watch here (3–5 min):** `https://drive.google.com/file/d/1a_l_hlnvasdkzCSQiftJS0Ae_GlYHfDt/view`

---

## Screenshots

| Human vs Human (Board & Valid Moves) | Wall Placement Preview | Human vs AI (Hard) |
| --- | --- | --- |
| ![HvH Screenshot](docs/screenshot_hvh.png) | ![Wall Preview](docs/screenshot_wall.png) | ![HvC Hard Screenshot](docs/screenshot_ai.png) |

---

## Features

* **Complete Standard 2-Player Rules:**
  * `9×9` board, `10` walls per player, opposite-baseline win condition.
  * Orthogonal pawn movement, straight jumps over adjacent pawns, and diagonal sidesteps when a straight jump is blocked by a wall or board edge.
  * Permanent 2-square horizontal/vertical walls with overlap and crossing prevention.
  * **Path Rule:** Enforced on every wall placement using **A\*** with vertical Manhattan distance $h(r, c) = |r - \text{goal\_row}|$ (accelerated with an exact cached-path edge-intersection check).
* **GUI (Zero Extra Installs):**
  * Clean Tkinter board with turn indicator, remaining wall counters, valid-move highlighting, live green/red wall hover preview, illegal-action feedback, Undo (`Z`), Reset (`N`), and last-AI-move search stats (`depth`, `nodes`, `time`).
  * AI moves run on a background thread so the window stays responsive during Hard AI's search.
* **Three Selectable AI Levels:**
  * **Easy:** `Random` (uniformly random legal move) or `Greedy` (shortest A\* path toward the goal).
  * **Medium:** Fixed-depth **Minimax** (default depth `3`) using our hand-designed evaluation function. Alpha-beta is switched on for speed; at the same depth it returns the same move as plain Minimax.
  * **Hard:** Minimax with **Alpha-Beta pruning**, **move ordering**, and **iterative deepening** under a strict `1.90s` safety cap (always returning a legal move inside the `2.0s` limit).
* **Automated Experiments:** Headless benchmark runner producing CSVs, text summaries, and matplotlib PNG charts for win rates, alpha-beta pruning savings, average iterative-deepening depth, and a weight-flip example.

---

## Project Architecture

```text
.
├── main.py                       # Launches the Tkinter desktop GUI
├── test_core.py                  # Unit tests for rules, jumps, walls, A*, and make/unmake
├── test_ai.py                    # Smoke tests for legality, pruning savings, and 2s deadline
├── core/                         # Pure game engine (no UI or AI dependencies)
│   ├── __init__.py
│   ├── state.py                  # 9x9 board, 8x8 h_walls/v_walls grids, O(1) make/unmake
│   ├── pathfinding.py            # A* shortest path + wall-intersection shortcut
│   └── rules.py                  # Movement, jumping, wall legality, win checks
├── ai/                           # Classical search & evaluation agents
│   ├── __init__.py
│   ├── base.py                   # Shared Agent interface returning (move, stats_dict)
│   ├── easy.py                   # RandomAgent & GreedyAgent
│   ├── eval.py                   # Hand-designed heuristic (path, walls, mobility, terminal)
│   └── search.py                 # MinimaxAgent (Medium) & AlphaBetaIDAgent (Hard)
├── ui/                           # Tkinter presentation layer
│   ├── __init__.py
│   └── app.py                    # Board canvas, controls, wall preview, background AI thread
└── experiments/
    ├── run_benchmarks.py         # Automated 50-game matchups, pruning test, & chart export
    └── results/                  # Generated CSVs, summary.txt, win_rates.png, pruning.png
```

---

## Installation & Setup

* **Python:** 3.9 or higher (Tkinter is included with standard Python on Windows/macOS).
* **Dependencies:** No extra packages are required to play the game or run tests. Only `matplotlib` is needed to export experiment charts:

```bash
git clone https://github.com/Abdo-0x04/AI-Project.git
cd <your-repo-folder>
pip install matplotlib   # Optional: only needed for experiments/run_benchmarks.py
```

---

## How to Run

### Launch the Game (GUI)

```bash
python main.py
```

### Run Tests

```bash
python test_core.py
python test_ai.py
```

### Run Benchmarks & Export Charts

```bash
# Quick smoke test (~1 minute: 4 games/matchup, 6 positions, 0.25s Hard limit)
python experiments/run_benchmarks.py --quick

# Full report run (50 alternating games/matchup, 20 pruning positions, 1.90s Hard limit)
python experiments/run_benchmarks.py
```

Medium and Hard are deterministic, so each pair of benchmark games starts from a seeded opening of 4 random moves, played once from each side (`--opening-plies` changes this, `0` disables it). The pruning comparison uses depth 3 by default.

Outputs are written to `experiments/results/` (`win_rates.csv`, `pruning.csv`, `win_rates.png`, `pruning.png`, `summary.txt`).

---

## Controls

| Action | Input |
| --- | --- |
| Move Pawn Mode | Click `Move Pawn (P)` or press `P`, then click a **green highlighted square** |
| Place Wall Mode | Click `Place Wall (W)` or press `W`, hover to preview (**green = legal**, **red = illegal**), left-click to place |
| Rotate Wall (H / V) | Press **`R`** or **Right-Click** anywhere on the board |
| Select Wall Orientation | Press `H` (Horizontal) or `V` (Vertical) |
| Undo Last Move | Click `Undo (Z)` or press `Z` (undoes both moves in Human vs AI) |
| New Game / Reset | Click `Reset (N)` or press `N` |

---

## Evaluation Function

| Weight | Default | Feature (yours minus opponent's, unless noted) |
| --- | --- | --- |
| `path` | `10.0` | Opponent's A\* shortest-path length minus yours |
| `walls` | `5.5` | Walls remaining |
| `tempo` | `3.0` | Bonus if it is your turn, penalty if not |
| `center` | `0.25` | Closeness to the central column |
| `mobility` | `0.2` | Number of legal pawn moves |
| `terminal` | `10000.0` | Win or loss, adjusted by `ply` to prefer faster wins |

The score is the weighted sum of these features.

---

## Team Members

| Name | Student ID | Role |
| --- | --- | --- |
| `[Member 1 Name]` | `[ID]` | Core Game Engine (`core/`) |
| `[Member 2 Name]` | `[ID]` | GUI & Demo Video (`ui/`) |
| `[Member 3 Name]` | `[ID]` | AI Evaluation & Search (`ai/`) |
| `[Member 4 Name]` | `[ID]` | Easy AI, Experiments & Report (`experiments/`) |

---

## Acknowledgments & Originality

Built for **CSE472s: Artificial Intelligence (Fall 2026)**. Official Quoridor rules from Gigamic / BoardGameGeek. Any external references or tools used during development are documented and cited in the submitted project report.
