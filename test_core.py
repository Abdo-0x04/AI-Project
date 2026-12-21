import time

from core import (
    GameState,
    get_legal_moves,
    get_legal_pawn_moves,
    get_legal_wall_moves,
    get_winner,
    is_game_over,
    is_legal_move,
    is_valid_wall_placement,
    shortest_path,
    shortest_path_length,
)


def test_initial_state() -> None:
    s = GameState()
    assert s.pawns == [(0, 4), (8, 4)]
    assert s.walls_left == [10, 10]
    assert s.current_player == 0
    assert get_winner(s) is None
    assert not is_game_over(s)
    assert set(get_legal_pawn_moves(s)) == {("M", 0, 3), ("M", 0, 5), ("M", 1, 4)}
    assert len(get_legal_wall_moves(s)) == 128
    assert shortest_path_length(s, 0) == 8
    assert shortest_path_length(s, 1) == 8


def test_straight_jump() -> None:
    s = GameState()
    s.pawns = [(3, 4), (4, 4)]
    s.current_player = 0
    moves = set(get_legal_pawn_moves(s))
    assert ("M", 5, 4) in moves
    assert ("M", 4, 3) not in moves
    assert ("M", 4, 5) not in moves


def test_diagonal_jump_blocked_by_wall() -> None:
    s = GameState()
    s.pawns = [(3, 4), (4, 4)]
    s.place_wall_raw("H", 4, 4)
    s.current_player = 0
    moves = set(get_legal_pawn_moves(s))
    assert ("M", 5, 4) not in moves
    assert ("M", 4, 3) in moves
    assert ("M", 4, 5) in moves


def test_diagonal_jump_blocked_by_edge() -> None:
    s = GameState()
    s.pawns = [(7, 4), (8, 4)]
    s.current_player = 0
    moves = set(get_legal_pawn_moves(s))
    assert ("M", 8, 3) in moves
    assert ("M", 8, 5) in moves
    assert ("M", 7, 3) in moves
    assert ("M", 7, 5) in moves


def test_diagonal_jump_partially_blocked() -> None:
    s = GameState()
    s.pawns = [(3, 4), (4, 4)]
    s.place_wall_raw("H", 4, 4)
    s.place_wall_raw("V", 4, 4)
    s.current_player = 0
    moves = set(get_legal_pawn_moves(s))
    assert ("M", 5, 4) not in moves
    assert ("M", 4, 5) not in moves
    assert ("M", 4, 3) in moves


def test_wall_overlap_and_crossing() -> None:
    s = GameState()
    assert is_valid_wall_placement(s, "H", 3, 3)
    s.make_move(("W", "H", 3, 3))
    assert not is_valid_wall_placement(s, "H", 3, 3)
    assert not is_valid_wall_placement(s, "V", 3, 3)
    assert not is_valid_wall_placement(s, "H", 3, 2)
    assert not is_valid_wall_placement(s, "H", 3, 4)
    assert is_valid_wall_placement(s, "H", 3, 5)


def test_path_rule_and_astar_detour() -> None:
    s = GameState()
    s.pawns = [(0, 0), (8, 4)]
    s.place_wall_raw("V", 0, 0)
    assert not is_valid_wall_placement(s, "H", 0, 0)
    assert not is_legal_move(s, ("W", "H", 0, 0))

    # Detour check
    s2 = GameState()
    s2.place_wall_raw("H", 2, 2)
    s2.place_wall_raw("H", 2, 4)
    p = shortest_path(s2, 0)
    assert p is not None and len(p) - 1 == shortest_path_length(s2, 0)
    assert p[0] == (0, 4) and p[-1][0] == 8


def test_make_and_unmake_symmetry() -> None:
    s = GameState()
    original = s.clone()
    moves = [("M", 1, 4), ("W", "H", 2, 3), ("M", 2, 4), ("W", "V", 5, 4)]
    for mv in moves:
        assert is_legal_move(s, mv)
        s.make_move(mv)
    assert s.move_count() == 4
    assert s.walls_left == [10, 8]
    for mv in reversed(moves):
        assert s.unmake_move() == mv
    assert s.pawns == original.pawns
    assert s.walls_left == original.walls_left
    assert s.current_player == original.current_player
    assert s.h_walls == original.h_walls
    assert s.v_walls == original.v_walls


def test_win_detection() -> None:
    s = GameState()
    s.pawns = [(7, 4), (1, 0)]
    s.current_player = 0
    s.make_move(("M", 8, 4))
    assert get_winner(s) == 0
    assert is_game_over(s)
    assert get_legal_moves(s) == []


def test_wall_generation_speed() -> None:
    s = GameState()
    t0 = time.perf_counter()
    for _ in range(20):
        assert len(get_legal_wall_moves(s)) == 128
    print(f"Avg legal wall generation (empty board): {(time.perf_counter() - t0) * 1000 / 20:.2f} ms")


if __name__ == "__main__":
    test_initial_state()
    test_straight_jump()
    test_diagonal_jump_blocked_by_wall()
    test_diagonal_jump_blocked_by_edge()
    test_diagonal_jump_partially_blocked()
    test_wall_overlap_and_crossing()
    test_path_rule_and_astar_detour()
    test_make_and_unmake_symmetry()
    test_win_detection()
    test_wall_generation_speed()
    print("ALL CORE TESTS PASSED.")