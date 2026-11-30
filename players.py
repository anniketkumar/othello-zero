"""Baseline players.

A player is a callable that takes a state and returns one of its legal actions.
"""
import numpy as np

from mcts import MCTS

WIN_SCORE = 10_000  # a finished game outweighs any positional score


def _pick(actions, scores, rng):
    """Action with the highest score, ties broken at random."""
    top = max(scores)
    return int(rng.choice([a for a, sc in zip(actions, scores) if sc == top]))


def random_player(game, rng=None):
    rng = rng or np.random.default_rng()

    def play(s):
        return int(rng.choice(game.legal_actions(s)))
    return play


def greedy_player(game, rng=None):
    """Plays the move that flips the most discs."""
    rng = rng or np.random.default_rng()

    def play(s):
        actions = game.legal_actions(s)
        # the next state is seen from the opponent, so my discs are the -1s
        scores = [int((game.next_state(s, a) == -1).sum()) for a in actions]
        return _pick(actions, scores, rng)
    return play


def square_weights(n):
    """Positional value of each square on an n x n Othello board."""
    w = np.zeros((n, n), dtype=np.int32)
    w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = 10
    for r in (0, n - 1):
        for c in (0, n - 1):
            dr = 1 if r == 0 else -1
            dc = 1 if c == 0 else -1
            w[r + dr, c + dc] = -50                  # X-square
            w[r, c + dc] = w[r + dr, c] = -20        # C-squares
            w[r, c] = 100
    return w


def heuristic_player(game, depth=2, rng=None):
    """Alpha-beta search on a positional score plus a mobility term."""
    rng = rng or np.random.default_rng()
    weights = square_weights(game.size)
    n_squares = game.size ** 2

    def mobility(s):
        return sum(a < n_squares for a in game.legal_actions(s))

    def evaluate(s):
        """Score for the player to move."""
        return int((weights * s).sum()) + 5 * (mobility(s) - mobility(-s))

    def value(s, depth, alpha, beta):
        if game.is_terminal(s):
            return WIN_SCORE * game.result(s)
        if depth == 0:
            return evaluate(s)
        best = -np.inf
        for a in game.legal_actions(s):
            best = max(best, -value(game.next_state(s, a), depth - 1, -beta, -alpha))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    def play(s):
        actions = game.legal_actions(s)
        scores, best = [], -np.inf
        for a in actions:
            # scores are integers, so searching above best - 1 keeps ties exact
            v = -value(game.next_state(s, a), depth - 1, -np.inf, 1 - best)
            scores.append(v)
            best = max(best, v)
        return _pick(actions, scores, rng)
    return play


def minimax_player(game, rng=None):
    """Perfect play by exhaustive search; only practical for tic-tac-toe."""
    rng = rng or np.random.default_rng()
    cache = {}

    def value(s):
        """Outcome with best play for the player to move."""
        key = s.tobytes()
        if key not in cache:
            if game.is_terminal(s):
                cache[key] = game.result(s)
            else:
                cache[key] = max(-value(game.next_state(s, a))
                                 for a in game.legal_actions(s))
        return cache[key]

    def play(s):
        actions = game.legal_actions(s)
        return _pick(actions, [-value(game.next_state(s, a)) for a in actions], rng)
    return play


def rollout_player(game, sims=200, rng=None):
    """Tree search with random playouts and no network (classic MCTS)."""
    rng = rng or np.random.default_rng()

    def playout(s):
        """Result of a random game from s, for the player to move at s."""
        mover_flips = 0
        while not game.is_terminal(s):
            s = game.next_state(s, int(rng.choice(game.legal_actions(s))))
            mover_flips ^= 1
        return -game.result(s) if mover_flips else game.result(s)

    def uniform_net(s):
        return np.zeros(game.action_size), float(playout(s))

    mcts = MCTS(game, uniform_net, sims=sims, rng=rng)
    return lambda s: mcts.choose(s)[0]


def random_opening(game, plies, rng):
    """A list of plies random moves from the start that has not ended the game."""
    s, moves = game.initial_state(), []
    for _ in range(plies):
        if game.is_terminal(s):
            break
        moves.append(int(rng.choice(game.legal_actions(s))))
        s = game.next_state(s, moves[-1])
    return moves


def play_game(game, first, second, opening=()):
    """Play one game, starting with the given moves, and return its result for the
    first player: 1, 0 or -1. The opening moves are made by whoever is due to move.
    """
    players = (first, second)
    s, turn = game.initial_state(), 0
    for a in opening:
        s = game.next_state(s, a)
        turn ^= 1
    while not game.is_terminal(s):
        s = game.next_state(s, players[turn](s))
        turn ^= 1
    result = game.result(s)
    return result if turn == 0 else -result


def match(game, a, b, n_games, opening_plies=0, rng=None):
    """Player a against b, moving first in every other game.

    With opening_plies > 0 each pair of games starts from the same random opening,
    once with each colour, which keeps the games varied but fair.
    Returns (wins, draws, losses) for a.
    """
    rng = rng or np.random.default_rng()
    tally = [0, 0, 0]
    for i in range(n_games):
        if i % 2 == 0:
            opening = random_opening(game, opening_plies, rng)
        r = (play_game(game, a, b, opening) if i % 2 == 0
             else -play_game(game, b, a, opening))
        tally[1 - r] += 1
    return tuple(tally)
