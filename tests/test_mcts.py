import numpy as np

from games import Othello, TicTacToe
from mcts import MCTS, mcts_player
from players import match, random_player


def uniform_net(s):
    return np.zeros(9), 0.0


def board(rows):
    """x = player to move, o = opponent, . = empty."""
    values = {"x": 1, "o": -1, ".": 0}
    return np.array([[values[c] for c in row] for row in rows], dtype=np.int8)


def test_takes_a_one_move_win():
    s = board(["xx.",
               "oo.",
               "..."])
    mcts = MCTS(TicTacToe(), uniform_net, sims=200, rng=np.random.default_rng(0))
    assert mcts.choose(s)[0] == 2


def test_blocks_a_one_move_loss():
    s = board(["o.x",
               "o..",
               ".x."])
    mcts = MCTS(TicTacToe(), uniform_net, sims=200, rng=np.random.default_rng(0))
    assert mcts.choose(s)[0] == 6


def test_visit_counts_add_up():
    mcts = MCTS(TicTacToe(), uniform_net, sims=200)
    root = mcts.search(TicTacToe().initial_state())
    assert root.N.sum() == 200
    assert np.isclose(mcts.pi(root).sum(), 1)


def test_illegal_moves_are_masked():
    g = TicTacToe()
    s = board(["x..",
               ".o.",
               "..."])
    # the network loves the two occupied squares
    def net(state):
        logits = np.zeros(9)
        logits[[0, 4]] = 50
        return logits, 0.0
    mcts = MCTS(g, net, sims=100)
    root = mcts.search(s)
    assert root.P[[0, 4]].sum() == 0
    assert np.isclose(root.P.sum(), 1)
    assert root.N[[0, 4]].sum() == 0
    assert mcts.choose(s)[0] in g.legal_actions(s)


def test_values_change_sign_at_each_level():
    g = TicTacToe()
    # the network always says the player to move is losing; it prefers low squares
    net = lambda s: (-5.0 * np.arange(9), -0.5)
    mcts = MCTS(g, net, sims=2)
    root = mcts.search(g.initial_state())
    child = root.children[0]
    # the leaf is bad for its mover, so good for the one who moved into it
    assert child.W[1] == 0.5 and child.N[1] == 1
    # one level up the sign flips again and cancels the first visit
    assert root.N[0] == 2 and root.W[0] == 0.0


def test_terminal_result_is_used_instead_of_the_network():
    s = board(["xx.",
               "oo.",
               "..."])
    # a network that is wrong about everything must not matter at the win
    mcts = MCTS(TicTacToe(), lambda s: (np.zeros(9), -1.0), sims=50)
    root = mcts.search(s)
    assert root.Q[2] == 1.0


def test_root_noise_changes_priors_but_not_the_cache():
    g = TicTacToe()
    mcts = MCTS(g, uniform_net, sims=0, rng=np.random.default_rng(0))
    root = mcts.search(g.initial_state(), noise=True)
    assert np.isclose(root.P.sum(), 1) and not np.allclose(root.P, 1 / 9)
    assert np.allclose(mcts._evaluate(g.initial_state())[0], 1 / 9)


def test_zero_sims_plays_the_top_legal_policy_move():
    g = TicTacToe()
    s = board(["x..",
               ".o.",
               "..."])
    def net(state):
        logits = np.zeros(9)
        logits[0] = 50  # occupied
        logits[5] = 3
        return logits, 0.0
    assert MCTS(g, net, sims=0).choose(s)[0] == 5


def test_self_play_samples_early_then_plays_the_most_visited():
    g = TicTacToe()
    mcts = MCTS(g, uniform_net, sims=30, sample_moves=2, rng=np.random.default_rng(0))
    s = g.initial_state()
    early = {mcts.choose(s, move_number=0, self_play=True)[0] for _ in range(40)}
    assert len(early) > 1
    a, pi = mcts.choose(s, move_number=2, self_play=True)
    assert pi[a] == pi.max()


def test_othello_moves_are_legal_and_cache_is_reused():
    g = Othello()
    calls = []

    def net(s):
        calls.append(1)
        return np.random.default_rng(len(calls)).normal(size=g.action_size), 0.0

    mcts = MCTS(g, net, sims=30)
    s = g.initial_state()
    assert mcts.choose(s)[0] in g.legal_actions(s)
    n = len(calls)
    mcts.choose(s)
    assert len(calls) == n


def test_mcts_player_beats_random_at_tic_tac_toe():
    g = TicTacToe()
    rng = np.random.default_rng(0)
    player = mcts_player(g, uniform_net, sims=100, rng=rng)
    wins, draws, losses = match(g, player, random_player(g, rng=rng), 20)
    assert wins >= 15 and losses == 0
