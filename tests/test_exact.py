import numpy as np

from exact import Solver, optimal_rate, perfect_player
from games import Othello, TicTacToe
from players import match, random_player


def test_tictactoe_is_a_draw_and_every_opening_move_is_known():
    solver = Solver(TicTacToe())
    s = TicTacToe().initial_state()
    assert solver.value(s) == 0
    assert solver.optimal_actions(s) == list(range(9))  # no opening move loses


def test_othello_4x4_second_player_wins():
    game = Othello(4)
    solver = Solver(game)
    assert solver.value(game.initial_state()) == -1
    assert len(solver.cache) == 58533


def test_perfect_player_never_loses_tictactoe():
    game = TicTacToe()
    rng = np.random.default_rng(0)
    perfect = perfect_player(Solver(game), rng)
    wins, draws, losses = match(game, perfect, random_player(game, rng=rng), 20)
    assert losses == 0
    assert optimal_rate(Solver(game), perfect, [game.initial_state()]) == 1.0
