import random

import numpy as np
import pytest

from games import Othello, TicTacToe
from games.othello import DIRECTIONS


def board(rows):
    """Build a board from strings: x = player to move, o = opponent, . = empty."""
    values = {"x": 1, "o": -1, ".": 0}
    return np.array([[values[c] for c in row] for row in rows], dtype=np.int8)


def reference_moves(s):
    """Slow, obvious legal-move finder to check the fast one against."""
    n = s.shape[0]
    found = []
    for r in range(n):
        for c in range(n):
            if s[r, c] != 0:
                continue
            for dr, dc in DIRECTIONS:
                i, j, seen = r + dr, c + dc, 0
                while 0 <= i < n and 0 <= j < n and s[i, j] == -1:
                    i, j, seen = i + dr, j + dc, seen + 1
                if seen and 0 <= i < n and 0 <= j < n and s[i, j] == 1:
                    found.append(r * n + c)
                    break
    return found


def random_position(game, rng, plies):
    s = game.initial_state()
    for _ in range(plies):
        if game.is_terminal(s):
            break
        s = game.next_state(s, rng.choice(game.legal_actions(s)))
    return s


# tic-tac-toe

def test_ttt_start():
    g = TicTacToe()
    s = g.initial_state()
    assert g.legal_actions(s) == list(range(9))
    assert not g.is_terminal(s)


def test_ttt_move_flips_perspective():
    g = TicTacToe()
    s = g.next_state(g.initial_state(), 4)
    assert s[1, 1] == -1
    assert (s == 1).sum() == 0
    assert 4 not in g.legal_actions(s)
    assert len(g.legal_actions(s)) == 8


def test_ttt_taken_square_rejected():
    g = TicTacToe()
    s = g.next_state(g.initial_state(), 0)
    with pytest.raises(ValueError):
        g.next_state(s, 0)


@pytest.mark.parametrize("line", [
    [0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6],
])
def test_ttt_every_line_wins(line):
    g = TicTacToe()
    s = np.zeros(9, dtype=np.int8)
    s[line] = -1  # the player who just moved owns the line
    s = s.reshape(3, 3)
    assert g.is_terminal(s)
    assert g.result(s) == -1
    assert g.legal_actions(s) == []


def test_ttt_full_game_win_for_first_player():
    g = TicTacToe()
    s = g.initial_state()
    for a in [0, 3, 1, 4, 2]:  # X takes the top row
        assert not g.is_terminal(s)
        s = g.next_state(s, a)
    assert g.is_terminal(s)
    assert g.result(s) == -1  # O is to move and has lost


def test_ttt_draw():
    g = TicTacToe()
    s = g.initial_state()
    for a in [0, 1, 2, 4, 3, 5, 7, 6, 8]:
        s = g.next_state(s, a)
    assert g.is_terminal(s)
    assert g.result(s) == 0


def test_ttt_full_board_with_win_is_a_win():
    g = TicTacToe()
    s = board(["ooo", "xxo", "oxx"])
    assert g.is_terminal(s)
    assert g.result(s) == -1


def test_ttt_encode():
    g = TicTacToe()
    s = g.next_state(g.initial_state(), 4)
    planes = g.encode(s)
    assert planes.shape == (3, 3, 3)
    assert planes[1, 1, 1] == 1 and planes[0].sum() == 0
    assert planes[2].sum() == 8 and planes[2, 1, 1] == 0


# Othello

def test_othello_defaults():
    g = Othello()
    assert g.size == 6
    assert g.action_size == 37


@pytest.mark.parametrize("size", [2, 3, 5, 7])
def test_othello_bad_size(size):
    with pytest.raises(ValueError):
        Othello(size)


@pytest.mark.parametrize("size", [4, 6, 8, 10])
def test_othello_start_position(size):
    g = Othello(size)
    s = g.initial_state()
    h = size // 2
    assert (s == 1).sum() == 2 and (s == -1).sum() == 2
    assert s[h - 1, h - 1] == s[h, h] == -1
    assert s[h - 1, h] == s[h, h - 1] == 1
    assert len(g.legal_actions(s)) == 4
    assert g.pass_action not in g.legal_actions(s)
    assert not g.is_terminal(s)


def test_othello_first_moves_8x8():
    g = Othello(8)
    # black's four opening moves: d3, c4, f5, e6
    assert sorted(g.legal_actions(g.initial_state())) == [19, 26, 37, 44]


def test_othello_flips_in_all_eight_directions():
    g = Othello(8)
    s = board([
        "........",
        "........",
        "..x.x.x.",
        "...ooo..",
        "..xo.ox.",
        "...ooo..",
        "..x.x.x.",
        "........",
    ])
    t = g.next_state(s, 4 * 8 + 4)
    # the mover's discs are now -1 because the state is seen by the opponent
    assert t[4, 4] == -1
    assert (t == 1).sum() == 0
    assert (t == -1).sum() == 8 + 8 + 1


def test_othello_flips_long_line_only_when_capped():
    g = Othello(8)
    s = board([
        "xoooo...",
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
        "........",
    ])
    assert g.legal_actions(s) == [5]
    t = g.next_state(s, 5)
    assert (t[0, :6] == -1).all()
    # the same row without a capping stone gives no move
    s = board(["ooooo...", *["........"] * 6, "x......."])
    assert 5 not in g.legal_actions(s)


def test_othello_gap_stops_flipping():
    g = Othello(8)
    s = board([
        "xo.o....",
        *["........"] * 7,
    ])
    # square 2 flips the o next to the x, but not the one past the gap it fills
    t = g.next_state(s, 2)
    assert list(t[0, :4]) == [-1, -1, -1, 1]


def test_othello_illegal_moves_rejected():
    g = Othello(6)
    s = g.initial_state()
    with pytest.raises(ValueError):
        g.next_state(s, 0)  # flips nothing
    with pytest.raises(ValueError):
        g.next_state(s, 2 * 6 + 2)  # occupied


def test_othello_forced_pass():
    g = Othello(4)
    s = board([
        "ox..",
        "....",
        "....",
        "....",
    ])
    assert g.legal_actions(s) == [g.pass_action]
    assert not g.is_terminal(s)
    t = g.next_state(s, g.pass_action)
    assert (t == -s).all()
    assert g.legal_actions(t) == [2]


def test_othello_single_pass_is_not_terminal_even_if_opponent_moves():
    g = Othello(4)
    s = board([
        "oxx.",
        "....",
        "....",
        "....",
    ])
    assert not g.is_terminal(s)  # I am stuck but the opponent can play at 3


def test_othello_game_end_and_result():
    g = Othello(4)
    s = board([
        "xooo",
        "....",
        "....",
        "....",
    ])
    assert g.is_terminal(s)
    assert g.legal_actions(s) == []
    assert g.result(s) == -1
    assert g.result(-s) == 1
    drawn = board(["xxoo", "....", "....", "...."])
    assert g.result(drawn) == 0


def test_othello_full_board_ends():
    g = Othello(4)
    s = np.ones((4, 4), dtype=np.int8)
    s[0, :2] = -1
    assert g.is_terminal(s)
    assert g.result(s) == 1


def test_othello_legal_moves_match_reference():
    rng = random.Random(1)
    for size in (4, 6, 8):
        g = Othello(size)
        for _ in range(60):
            s = random_position(g, rng, rng.randrange(0, 40))
            expected = reference_moves(s)
            actual = [a for a in g.legal_actions(s) if a != g.pass_action]
            assert sorted(actual) == sorted(expected)


def test_othello_random_games_finish():
    rng = random.Random(2)
    g = Othello(6)
    for _ in range(20):
        s = g.initial_state()
        discs = 4
        for _ in range(200):
            if g.is_terminal(s):
                break
            a = rng.choice(g.legal_actions(s))
            s = g.next_state(s, a)
            if a != g.pass_action:
                discs += 1
            assert (s != 0).sum() == discs
        assert g.is_terminal(s)
        assert g.result(s) == -g.result(-s)


def test_othello_encode_matches_legal_actions():
    rng = random.Random(3)
    g = Othello(6)
    for _ in range(30):
        s = random_position(g, rng, rng.randrange(0, 30))
        planes = g.encode(s)
        assert planes.shape == (3, 6, 6)
        assert np.array_equal(planes[0], s == 1)
        assert np.array_equal(planes[1], s == -1)
        squares = [a for a in g.legal_actions(s) if a < 36]
        assert sorted(np.flatnonzero(planes[2])) == sorted(squares)


def test_othello_render():
    g = Othello(4)
    text = g.render(g.initial_state())
    assert text.splitlines()[0].split() == ["a", "b", "c", "d"]
    assert text.count("X") == 2 and text.count("O") == 2


# symmetries

def test_symmetries_are_eight_distinct_transforms():
    g = Othello(6)
    planes = np.zeros((3, 6, 6), dtype=np.float32)
    planes[0, 0, 1] = 1  # a position with no symmetry of its own
    planes[1, 2, 0] = 1
    planes[2, 0, 3] = 1
    pi = np.arange(g.action_size, dtype=np.float32)
    out = g.symmetries(planes, pi)
    assert len(out) == 8
    assert len({p.tobytes() for p, _ in out}) == 8
    assert len({q.tobytes() for _, q in out}) == 8
    for p, q in out:
        assert p.shape == (3, 6, 6) and q.shape == (37,)
        assert q[36] == pi[36]  # pass probability untouched
        assert sorted(q) == sorted(pi)


def test_symmetries_move_planes_and_policy_together():
    rng = random.Random(4)
    g = Othello(6)
    for _ in range(20):
        s = random_position(g, rng, rng.randrange(1, 30))
        if g.is_terminal(s):
            continue
        pi = np.zeros(g.action_size, dtype=np.float32)
        legal = g.legal_actions(s)
        pi[legal] = 1 / len(legal)
        for p, q in g.symmetries(g.encode(s), pi):
            # the legal-move plane must still line up with the policy's support
            support = np.flatnonzero(q[:36])
            assert sorted(support) == sorted(np.flatnonzero(p[2].ravel()))
            assert q[36] == pi[36]


def test_symmetries_match_transformed_boards():
    rng = random.Random(5)
    g = Othello(6)
    s = random_position(g, rng, 25)
    transformed = []
    for k in range(4):
        for flip in (False, True):
            t = np.rot90(s, k)
            transformed.append(t[:, ::-1] if flip else t)
    pi = np.zeros(g.action_size, dtype=np.float32)
    got = sorted(p.tobytes() for p, _ in g.symmetries(g.encode(s), pi))
    want = sorted(g.encode(np.ascontiguousarray(t)).tobytes() for t in transformed)
    assert got == want


def test_tictactoe_symmetries():
    g = TicTacToe()
    s = g.next_state(g.next_state(g.initial_state(), 0), 5)
    pi = np.zeros(9, dtype=np.float32)
    pi[0] = 1
    out = g.symmetries(g.encode(s), pi)
    assert len(out) == 8
    # the single policy peak always sits on one of the four corners
    assert {int(np.argmax(q)) for _, q in out} == {0, 2, 6, 8}


# move generation counts

def perft(g, s, depth):
    if depth == 0:
        return 1
    return sum(perft(g, g.next_state(s, a), depth - 1) for a in g.legal_actions(s))


@pytest.mark.parametrize("depth, nodes", [(1, 4), (2, 12), (3, 56), (4, 244), (5, 1396), (6, 8200)])
def test_othello_perft_8x8(depth, nodes):
    g = Othello(8)
    assert perft(g, g.initial_state(), depth) == nodes
