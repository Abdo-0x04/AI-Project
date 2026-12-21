"""Quick smoke test & pruning check for the ai/ package."""

from core import GameState, is_legal_move
from ai import AlphaBetaIDAgent, GreedyAgent, MinimaxAgent, RandomAgent


def test_agents_return_legal_moves() -> None:
    s = GameState()
    for agent in [
        RandomAgent(seed=42),
        GreedyAgent(seed=42),
        MinimaxAgent(depth=2, use_alpha_beta=False),
        MinimaxAgent(depth=2, use_alpha_beta=True),
        AlphaBetaIDAgent(time_limit=1.0),
    ]:
        mv, stats = agent.choose_move(s)
        assert is_legal_move(s, mv), f"{agent.name} returned illegal move {mv}"
        print(f"{agent.name:24s} -> {mv} | {stats}")


def test_alphabeta_matches_minimax_and_prunes() -> None:
    s = GameState()
    s.make_move(("M", 1, 4))
    s.make_move(("M", 7, 4))

    mm_plain = MinimaxAgent(depth=2, use_alpha_beta=False)
    mm_ab = MinimaxAgent(depth=2, use_alpha_beta=True)

    _, stats_plain = mm_plain.choose_move(s)
    _, stats_ab = mm_ab.choose_move(s)

    assert stats_plain["score"] == stats_ab["score"], "Alpha-beta score mismatch!"
    assert stats_ab["nodes"] < stats_plain["nodes"], "Expected pruning savings!"
    savings = (1.0 - stats_ab["nodes"] / stats_plain["nodes"]) * 100.0
    print(
        f"Pruning @ depth 2: plain={stats_plain['nodes']} nodes vs "
        f"alpha-beta={stats_ab['nodes']} nodes ({savings:.1f}% saved)"
    )


def test_hard_ai_respects_time_limit() -> None:
    s = GameState()
    hard = AlphaBetaIDAgent(time_limit=1.90)
    mv, stats = hard.choose_move(s)
    assert is_legal_move(s, mv)
    assert stats["elapsed_ms"] < 2000.0, f"Exceeded 2s limit: {stats['elapsed_ms']:.1f} ms"
    print(
        f"Hard AI @ 1.90s limit -> {mv} | depth={stats['depth']} | "
        f"nodes={stats['nodes']} | {stats['elapsed_ms']:.1f} ms"
    )


if __name__ == "__main__":
    test_agents_return_legal_moves()
    test_alphabeta_matches_minimax_and_prunes()
    test_hard_ai_respects_time_limit()
    print("ALL AI TESTS PASSED.")