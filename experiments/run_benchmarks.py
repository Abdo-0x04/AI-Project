from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ai import (
    AlphaBetaIDAgent,
    DEFAULT_WEIGHTS,
    GreedyAgent,
    MinimaxAgent,
    RandomAgent,
    evaluate,
)
from core import (
    GameState,
    get_legal_moves,
    get_legal_pawn_moves,
    get_legal_wall_moves,
    get_winner,
    is_game_over,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def random_opening(seed: int, plies: int) -> GameState:
    """Build a reproducible starting position from a few random moves.

    Medium and Hard have no randomness, so without this every game between
    them would follow almost the same line. Each ply is a pawn move or a wall
    with equal probability (walls would otherwise dominate the move list).
    """
    rng = random.Random(seed)
    state = GameState()
    for _ in range(plies):
        pawns = get_legal_pawn_moves(state)
        walls = get_legal_wall_moves(state)
        moves = walls if walls and rng.random() < 0.5 else pawns
        state.make_move(rng.choice(moves))
    return state


def play_game(
    agent0, agent1, max_plies: int = 160, start: Optional[GameState] = None
) -> Tuple[Optional[int], int, List[int], List[int]]:
    """Play one headless game.

    Returns (winner_or_None, plies, middlegame_hard_depths, endgame_hard_depths).
    """
    state = GameState() if start is None else start.clone()
    agents = (agent0, agent1)
    mid_depths: List[int] = []
    end_depths: List[int] = []

    while not is_game_over(state) and state.move_count() < max_plies:
        active = agents[state.current_player]
        has_walls = state.walls_left[0] > 0 or state.walls_left[1] > 0
        move, stats = active.choose_move(state)
        if isinstance(active, AlphaBetaIDAgent):
            d = int(stats.get("depth", 0))
            if has_walls:
                mid_depths.append(d)
            else:
                end_depths.append(d)
        state.make_move(move)

    return get_winner(state), state.move_count(), mid_depths, end_depths


def run_matchup(
    label: str, make_a, make_b, num_games: int, max_plies: int = 160, opening_plies: int = 4
) -> Tuple[Dict[str, object], List[int], List[int]]:
    """Run `num_games` alternating sides (half A=P0, half B=P0)."""
    a_wins = 0
    b_wins = 0
    draws = 0
    total_plies = 0
    mid_depths: List[int] = []
    end_depths: List[int] = []
    t0 = time.perf_counter()

    for i in range(num_games):
        a_is_p0 = (i % 2 == 0)
        ag_a = make_a(i)
        ag_b = make_b(i)
        # Games 0-1 share an opening, 2-3 the next one, so each side plays both.
        start = random_opening(1000 + i // 2, opening_plies)

        if a_is_p0:
            winner, plies, md, ed = play_game(ag_a, ag_b, max_plies=max_plies, start=start)
            if winner == 0:
                a_wins += 1
            elif winner == 1:
                b_wins += 1
            else:
                draws += 1
        else:
            winner, plies, md, ed = play_game(ag_b, ag_a, max_plies=max_plies, start=start)
            if winner == 1:
                a_wins += 1
            elif winner == 0:
                b_wins += 1
            else:
                draws += 1

        total_plies += plies
        mid_depths.extend(md)
        end_depths.extend(ed)

        if (i + 1) % max(1, num_games // 5) == 0 or (i + 1) == num_games:
            print(
                f"  [{label}] {i + 1}/{num_games} done | A={a_wins}, B={b_wins}, D={draws}",
                flush=True,
            )

    row = {
        "matchup": label,
        "games": num_games,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_win_rate_pct": round(100.0 * a_wins / num_games, 1),
        "b_win_rate_pct": round(100.0 * b_wins / num_games, 1),
        "avg_plies": round(total_plies / num_games, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return row, mid_depths, end_depths


def sample_positions(count: int = 20, seed: int = 123) -> List[GameState]:
    """Generate `count` diverse, valid Quoridor positions across game phases."""
    rng = random.Random(seed)
    positions: List[GameState] = []
    attempts = 0
    while len(positions) < count and attempts < count * 10:
        attempts += 1
        s = GameState()
        for _ in range(rng.randint(2, 14)):
            if is_game_over(s):
                break
            moves = get_legal_moves(s)
            if not moves:
                break
            s.make_move(rng.choice(moves))
        if not is_game_over(s):
            positions.append(s)
    return positions


def run_pruning_experiment(
    positions: List[GameState], depth: int = 3
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    """Compare exact node counts of plain Minimax vs Alpha-Beta at identical depth."""
    plain = MinimaxAgent(depth=depth, use_alpha_beta=False)
    ab = MinimaxAgent(depth=depth, use_alpha_beta=True)

    rows: List[Dict[str, object]] = []
    print(f"\nRunning pruning comparison on {len(positions)} positions (depth={depth})...")

    for idx, state in enumerate(positions, start=1):
        _, s_plain = plain.choose_move(state.clone())
        _, s_ab = ab.choose_move(state.clone())
        assert s_plain["score"] == s_ab["score"], (
            f"Score mismatch on position {idx}: {s_plain['score']} vs {s_ab['score']}"
        )
        n_plain = int(s_plain["nodes"])
        n_ab = int(s_ab["nodes"])
        saved_pct = 100.0 * (1.0 - n_ab / n_plain) if n_plain > 0 else 0.0
        rows.append(
            {
                "position": idx,
                "plies": state.move_count(),
                "depth": depth,
                "plain_nodes": n_plain,
                "ab_nodes": n_ab,
                "saved_pct": round(saved_pct, 1),
                "plain_ms": round(float(s_plain["elapsed_ms"]), 1),
                "ab_ms": round(float(s_ab["elapsed_ms"]), 1),
            }
        )

    avg_plain = sum(r["plain_nodes"] for r in rows) / len(rows)
    avg_ab = sum(r["ab_nodes"] for r in rows) / len(rows)
    avg_saved = 100.0 * (1.0 - avg_ab / avg_plain) if avg_plain > 0 else 0.0
    summary = {
        "avg_plain_nodes": round(avg_plain, 1),
        "avg_ab_nodes": round(avg_ab, 1),
        "avg_saved_pct": round(avg_saved, 1),
    }
    print(
        f"  Avg plain={summary['avg_plain_nodes']:.1f} | "
        f"Avg AB={summary['avg_ab_nodes']:.1f} | Saved={summary['avg_saved_pct']:.1f}%"
    )
    return rows, summary


def run_tt_experiment(
    positions: List[GameState], depth: int = 3
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    """Bonus (+10%): compare Alpha-Beta ID with vs without Transposition Table at fixed depth."""
    no_tt = AlphaBetaIDAgent(time_limit=30.0, max_depth=depth, use_tt=False)
    with_tt = AlphaBetaIDAgent(time_limit=30.0, max_depth=depth, use_tt=True)

    rows: List[Dict[str, object]] = []
    print(f"\nRunning TT vs No-TT comparison on {len(positions)} positions (max_depth={depth})...")

    for idx, state in enumerate(positions, start=1):
        _, s_no = no_tt.choose_move(state.clone())
        _, s_tt = with_tt.choose_move(state.clone())
        n_no = int(s_no["nodes"])
        n_tt = int(s_tt["nodes"])
        saved_pct = 100.0 * (1.0 - n_tt / n_no) if n_no > 0 else 0.0
        rows.append(
            {
                "position": idx,
                "plies": state.move_count(),
                "depth": depth,
                "no_tt_nodes": n_no,
                "with_tt_nodes": n_tt,
                "tt_hits": int(s_tt.get("tt_hits", 0)),
                "saved_pct": round(saved_pct, 1),
                "no_tt_ms": round(float(s_no["elapsed_ms"]), 1),
                "with_tt_ms": round(float(s_tt["elapsed_ms"]), 1),
            }
        )

    avg_no = sum(r["no_tt_nodes"] for r in rows) / len(rows)
    avg_tt = sum(r["with_tt_nodes"] for r in rows) / len(rows)
    avg_hits = sum(r["tt_hits"] for r in rows) / len(rows)
    avg_saved = 100.0 * (1.0 - avg_tt / avg_no) if avg_no > 0 else 0.0
    summary = {
        "avg_no_tt_nodes": round(avg_no, 1),
        "avg_with_tt_nodes": round(avg_tt, 1),
        "avg_tt_hits": round(avg_hits, 1),
        "avg_saved_pct": round(avg_saved, 1),
    }
    print(
        f"  Avg No-TT={summary['avg_no_tt_nodes']:.1f} | "
        f"Avg With-TT={summary['avg_with_tt_nodes']:.1f} | "
        f"Avg TT hits={summary['avg_tt_hits']:.1f} | Saved={summary['avg_saved_pct']:.1f}%"
    )
    return rows, summary


def run_weight_flip_example() -> Dict[str, object]:
    """Demonstrate how changing the `walls` weight flips the AI's chosen move."""
    s = GameState()
    s.pawns = [(4, 0), (5, 4)]
    s.place_wall_raw("H", 4, 2)
    s.current_player = 0

    w_normal = dict(DEFAULT_WEIGHTS, walls=2.0)
    w_hoard = dict(DEFAULT_WEIGHTS, walls=15.0)
    pawn_move = ("M", 5, 0)
    wall_move = ("W", "H", 4, 4)

    s.make_move(pawn_move)
    p_norm = evaluate(s, 0, w_normal)
    p_hoard = evaluate(s, 0, w_hoard)
    s.unmake_move()

    s.make_move(wall_move)
    w_norm_score = evaluate(s, 0, w_normal)
    w_hoard_score = evaluate(s, 0, w_hoard)
    s.unmake_move()

    m_norm, _ = MinimaxAgent(depth=1, use_alpha_beta=True, weights=w_normal).choose_move(s.clone())
    m_hoard, _ = MinimaxAgent(depth=1, use_alpha_beta=True, weights=w_hoard).choose_move(s.clone())

    return {
        "state": "P0=(4,0), P1=(5,4), wall H@(4,2), Turn=P0, Walls=[10,10]",
        "pawn_move": str(pawn_move),
        "wall_move": str(wall_move),
        "normal_walls_w": w_normal["walls"],
        "normal_pawn_score": p_norm,
        "normal_wall_score": w_norm_score,
        "normal_choice": str(m_norm),
        "hoard_walls_w": w_hoard["walls"],
        "hoard_pawn_score": p_hoard,
        "hoard_wall_score": w_hoard_score,
        "hoard_choice": str(m_hoard),
    }


def save_csv(path: str, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_win_rates(rows: List[Dict[str, object]], out_path: str) -> None:
    labels = [r["matchup"] for r in rows]
    a_rates = [r["a_win_rate_pct"] for r in rows]
    b_rates = [r["b_win_rate_pct"] for r in rows]
    draws = [100.0 * r["draws"] / r["games"] for r in rows]

    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x, a_rates, label="Player A win %", color="#2563EB")
    ax.bar(x, b_rates, bottom=a_rates, label="Player B win %", color="#DC2626")
    bottoms = [a + b for a, b in zip(a_rates, b_rates)]
    ax.bar(x, draws, bottom=bottoms, label="Draw %", color="#94A3B8")

    ax.set_ylabel("Percentage of Games (%)")
    ax.set_title("Quoridor AI Matchup Win Rates (Alternating Sides)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right")

    for i, (a, b) in enumerate(zip(a_rates, b_rates)):
        if a >= 8:
            ax.text(i, a / 2, f"{a:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        if b >= 8:
            ax.text(i, a + b / 2, f"{b:.0f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pruning(rows: List[Dict[str, object]], summary: Dict[str, float], depth: int, out_path: str) -> None:
    pos = [r["position"] for r in rows]
    plain = [r["plain_nodes"] for r in rows]
    ab = [r["ab_nodes"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.4
    ax.bar([p - width / 2 for p in pos], plain, width=width, label="Plain Minimax", color="#64748B")
    ax.bar([p + width / 2 for p in pos], ab, width=width, label="Alpha-Beta Pruning", color="#16A34A")

    ax.set_xlabel("Test Position Index")
    ax.set_ylabel("Nodes Searched per Move")
    ax.set_title(
        f"Nodes Searched at Depth {depth}: Plain Minimax vs Alpha-Beta "
        f"(Avg Savings: {summary['avg_saved_pct']:.1f}%)"
    )
    ax.set_xticks(pos)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_tt_comparison(rows: List[Dict[str, object]], summary: Dict[str, float], depth: int, out_path: str) -> None:
    pos = [r["position"] for r in rows]
    no_tt = [r["no_tt_nodes"] for r in rows]
    with_tt = [r["with_tt_nodes"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    width = 0.4
    ax.bar([p - width / 2 for p in pos], no_tt, width=width, label="Alpha-Beta (No TT)", color="#F59E0B")
    ax.bar([p + width / 2 for p in pos], with_tt, width=width, label="Alpha-Beta + Transposition Table", color="#2563EB")

    ax.set_xlabel("Test Position Index")
    ax.set_ylabel("Cumulative Nodes (Iterative Deepening)")
    ax.set_title(
        f"Transposition Table Savings up to Depth {depth} "
        f"(Avg Saved: {summary['avg_saved_pct']:.1f}%, Avg TT Hits: {summary['avg_tt_hits']:.1f})"
    )
    ax.set_xticks(pos)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSE472s Quoridor AI experiments.")
    parser.add_argument("--games", type=int, default=50, help="Games per matchup (default: 50)")
    parser.add_argument("--positions", type=int, default=20, help="Positions for pruning/TT tests (default: 20)")
    parser.add_argument("--prune-depth", type=int, default=3, help="Depth for pruning test (default: 3)")
    parser.add_argument("--tt-depth", type=int, default=4, help="Max depth for TT vs No-TT test (default: 4)")
    parser.add_argument("--medium-depth", type=int, default=3, help="Fixed depth for Medium AI (default: 3)")
    parser.add_argument("--hard-time", type=float, default=1.90, help="Time limit (s) for Hard AI (default: 1.90)")
    parser.add_argument("--opening-plies", type=int, default=4, help="Random moves before each game pair (default: 4)")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (4 games, 6 positions, 0.25s Hard)")
    args = parser.parse_args()

    if args.quick:
        args.games = 4
        args.positions = 6
        args.medium_depth = 2
        args.prune_depth = 2
        args.tt_depth = 3
        args.hard_time = 0.25

    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(
        f"=== Quoridor Benchmark Suite (games={args.games}, medium_d={args.medium_depth}, "
        f"hard_t={args.hard_time}s, tt_d={args.tt_depth}) ==="
    )

    matchups = [
        ("Random vs Medium", lambda i: RandomAgent(seed=100 + i), lambda i: MinimaxAgent(depth=args.medium_depth, use_alpha_beta=True)),
        ("Random vs Hard", lambda i: RandomAgent(seed=200 + i), lambda i: AlphaBetaIDAgent(time_limit=args.hard_time)),
        ("Greedy vs Medium", lambda i: GreedyAgent(seed=300 + i), lambda i: MinimaxAgent(depth=args.medium_depth, use_alpha_beta=True)),
        ("Greedy vs Hard", lambda i: GreedyAgent(seed=400 + i), lambda i: AlphaBetaIDAgent(time_limit=args.hard_time)),
        ("Medium vs Hard", lambda i: MinimaxAgent(depth=args.medium_depth, use_alpha_beta=True), lambda i: AlphaBetaIDAgent(time_limit=args.hard_time)),
    ]

    matchup_rows: List[Dict[str, object]] = []
    all_mid_depths: List[int] = []
    all_end_depths: List[int] = []
    for label, make_a, make_b in matchups:
        print(f"\nMatchup: {label} ({args.games} games, alternating sides)")
        row, md, ed = run_matchup(label, make_a, make_b, num_games=args.games, opening_plies=args.opening_plies)
        matchup_rows.append(row)
        all_mid_depths.extend(md)
        all_end_depths.extend(ed)

    all_depths = all_mid_depths + all_end_depths
    avg_all = round(sum(all_depths) / len(all_depths), 2) if all_depths else 0.0
    avg_mid = round(sum(all_mid_depths) / len(all_mid_depths), 2) if all_mid_depths else 0.0
    avg_end = round(sum(all_end_depths) / len(all_end_depths), 2) if all_end_depths else 0.0

    # Shared test positions for fair pruning & TT comparisons
    positions = sample_positions(args.positions)
    pruning_rows, pruning_summary = run_pruning_experiment(positions, depth=args.prune_depth)
    tt_rows, tt_summary = run_tt_experiment(positions, depth=args.tt_depth)
    flip = run_weight_flip_example()

    # Export CSVs & PNG charts
    save_csv(os.path.join(RESULTS_DIR, "win_rates.csv"), matchup_rows)
    save_csv(os.path.join(RESULTS_DIR, "pruning.csv"), pruning_rows)
    save_csv(os.path.join(RESULTS_DIR, "tt_comparison.csv"), tt_rows)
    plot_win_rates(matchup_rows, os.path.join(RESULTS_DIR, "win_rates.png"))
    plot_pruning(pruning_rows, pruning_summary, args.prune_depth, os.path.join(RESULTS_DIR, "pruning.png"))
    plot_tt_comparison(tt_rows, tt_summary, args.tt_depth, os.path.join(RESULTS_DIR, "tt_comparison.png"))

    summary_path = os.path.join(RESULTS_DIR, "summary.txt")
    lines = [
        "=== CSE472s Quoridor Experiment Summary ===",
        f"Config: games={args.games}, medium_depth={args.medium_depth}, hard_time={args.hard_time}s, "
        f"prune_depth={args.prune_depth}, tt_depth={args.tt_depth}, opening_plies={args.opening_plies}",
        "",
        "1. Win Rates (Player A vs Player B, alternating sides):",
    ]
    for r in matchup_rows:
        lines.append(
            f"   - {r['matchup']}: A={r['a_wins']} ({r['a_win_rate_pct']}%), "
            f"B={r['b_wins']} ({r['b_win_rate_pct']}%), Draws={r['draws']}, Avg plies={r['avg_plies']}"
        )
    lines.extend([
        "",
        "2. Iterative Deepening (Hard AI completed depth):",
        f"   - Overall:    {avg_all} ({len(all_depths)} moves)",
        f"   - Middlegame: {avg_mid} ({len(all_mid_depths)} moves, walls remaining > 0)",
        f"   - Endgame:    {avg_end} ({len(all_end_depths)} moves, both players at 0 walls)",
        "",
        f"3. Pruning @ depth {args.prune_depth} ({args.positions} positions):",
        f"   - Avg plain Minimax nodes: {pruning_summary['avg_plain_nodes']}",
        f"   - Avg Alpha-Beta nodes:    {pruning_summary['avg_ab_nodes']}",
        f"   - Avg savings:             {pruning_summary['avg_saved_pct']}%",
        "",
        f"4. Bonus — Transposition Table vs No-TT up to depth {args.tt_depth} ({args.positions} positions):",
        f"   - Avg No-TT nodes:         {tt_summary['avg_no_tt_nodes']}",
        f"   - Avg With-TT nodes:       {tt_summary['avg_with_tt_nodes']}",
        f"   - Avg TT hits per move:    {tt_summary['avg_tt_hits']}",
        f"   - Avg savings:             {tt_summary['avg_saved_pct']}%",
        "",
        "5. Weight-Flip Example (Section 3.4):",
        f"   - Board: {flip['state']}",
        f"   - walls_w={flip['normal_walls_w']}: pawn {flip['pawn_move']} -> {flip['normal_pawn_score']}, "
        f"wall {flip['wall_move']} -> {flip['normal_wall_score']} | AI chose {flip['normal_choice']}",
        f"   - walls_w={flip['hoard_walls_w']}: pawn {flip['pawn_move']} -> {flip['hoard_pawn_score']}, "
        f"wall {flip['wall_move']} -> {flip['hoard_wall_score']} | AI chose {flip['hoard_choice']}",
    ])
    summary_text = "\n".join(lines)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")

    print("\n" + summary_text)
    print(f"\nSaved CSVs, summary, and PNG charts to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()