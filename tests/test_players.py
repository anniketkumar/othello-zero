import numpy as np

from games import Othello, TicTacToe
from players import (greedy_player, heuristic_player, match, minimax_player,
                     play_game, random_player, square_weights)


def test_random_and_greedy_play_legal_moves():
    g = Othello()
    rng = np.random.default_rng(0)
    for make in (random_player, greedy_player):
        player = make(g, rng=rng)
        s = g.initial_state()
        while not g.is_terminal(s):
            a = player(s)
            assert a in g.legal_actions(s)
            s = g.next_state(s, a)


def test_greedy_maximises_flips():
    g = Othello()
    rng = np.random.default_rng(1)
    greedy = greedy_player(g, rng=rng)
    s = g.initial_state()
    for _ in range(12):
        flips = {a: int((g.next_state(s, a) == -1).sum()) for a in g.legal_actions(s)}
        a = greedy(s)
        assert flips[a] == max(flips.values())
        s = g.next_state(s, a)


def test_greedy_passes_only_when_forced():
    g = Othello(4)
    s = np.array([[-1, 1, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=np.int8)
    assert g.legal_actions(s) == [g.pass_action]
    assert greedy_player(g)(s) == g.pass_action


def test_square_weights():
    w = square_weights(6)
    assert w[0, 0] == w[5, 5] == 100
    assert w[1, 1] == w[4, 4] == -50
    assert w[0, 1] == w[1, 0] == w[5, 4] == -20
    assert w[0, 2] == w[2, 5] == 10
    assert w[2, 2] == 0
    assert square_weights(8).shape == (8, 8)


def test_heuristic_plays_legal_moves_on_other_sizes():
    for size in (4, 8):
        g = Othello(size)
        player = heuristic_player(g, rng=np.random.default_rng(2))
        s = g.initial_state()
        while not g.is_terminal(s):
            a = player(s)
            assert a in g.legal_actions(s)
            s = g.next_state(s, a)


def test_heuristic_takes_a_free_corner():
    g = Othello(4)
    # the only way to take the corner at a1 is to flip b1 with c1 behind it
    s = np.array([[0, -1, 1, 0],
                  [0, 1, 0, 0],
                  [0, 0, 0, 0],
                  [0, 0, 0, 0]], dtype=np.int8)
    assert heuristic_player(g)(s) == 0


def test_minimax_never_loses_at_tic_tac_toe():
    g = TicTacToe()
    rng = np.random.default_rng(3)
    wins, draws, losses = match(g, minimax_player(g, rng=rng), random_player(g, rng=rng), 100)
    assert losses == 0 and wins > 0
    assert match(g, minimax_player(g, rng=rng), minimax_player(g, rng=rng), 10) == (0, 10, 0)


def scripted(moves):
    moves = iter(moves)
    return lambda s: next(moves)


def test_play_game_result_is_from_first_players_view():
    g = TicTacToe()
    assert play_game(g, scripted([0, 1, 2]), scripted([3, 4])) == 1
    assert play_game(g, scripted([0, 1, 8]), scripted([3, 4, 5])) == -1


def test_match_counts_every_game():
    g = Othello()
    rng = np.random.default_rng(4)
    result = match(g, random_player(g, rng=rng), random_player(g, rng=rng), 20)
    assert sum(result) == 20


def test_heuristic_beats_greedy():
    g = Othello()
    rng = np.random.default_rng(5)
    wins, draws, losses = match(g, heuristic_player(g, rng=rng), greedy_player(g, rng=rng), 100)
    print(f"heuristic vs greedy: {wins}-{draws}-{losses}")
    assert wins >= 70
