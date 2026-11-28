"""AlphaZero-style Monte Carlo tree search.

The network is any callable taking a state and returning (policy logits over all
actions, value). The value is for the player to move, in [-1, 1]. Every value in
the tree is from the point of view of the player to move at that position.
"""
import numpy as np


class Node:
    """A position, with visit statistics for each of its outgoing edges."""

    def __init__(self, state, legal, prior, value, terminal=False):
        self.state = state
        self.mask = np.zeros(len(prior), dtype=bool)
        self.mask[legal] = True
        self.P = prior                    # prior probability of each action
        self.N = np.zeros(len(prior))     # visit counts
        self.W = np.zeros(len(prior))     # total value, for the player to move here
        self.value = value                # network value, or true result if terminal
        self.terminal = terminal
        self.children = {}

    @property
    def Q(self):
        return np.divide(self.W, self.N, out=np.zeros_like(self.W), where=self.N > 0)

    def best_action(self, c_puct):
        # max(.., 1) keeps the prior in play on the very first visit, when sum N is 0
        u = c_puct * self.P * np.sqrt(max(self.N.sum(), 1)) / (1 + self.N)
        return int(np.argmax(np.where(self.mask, self.Q + u, -np.inf)))


class MCTS:
    """Search from a position with a fixed number of simulations.

    sims and sample_moves default to the Othello settings; tic-tac-toe uses 25 and 2.
    With sims=0 there is no search and the raw policy's top legal move is played.
    """

    def __init__(self, game, net, sims=50, c_puct=1.5, sample_moves=8,
                 noise_alpha=1.0, noise_frac=0.25, rng=None):
        self.game = game
        self.net = net
        self.sims = sims
        self.c_puct = c_puct
        self.sample_moves = sample_moves
        self.noise_alpha = noise_alpha
        self.noise_frac = noise_frac
        self.rng = rng or np.random.default_rng()
        self.cache = {}

    def clear_cache(self):
        """Forget network outputs; call this whenever the network changes."""
        self.cache.clear()

    def _evaluate(self, s):
        """Masked policy over all actions and value for a non-terminal state."""
        key = s.tobytes()
        if key not in self.cache:
            logits, value = self.net(s)
            logits = np.asarray(logits, dtype=np.float64)
            legal = self.game.legal_actions(s)
            z = np.exp(logits[legal] - logits[legal].max())
            prior = np.zeros(self.game.action_size)
            prior[legal] = z / z.sum()
            self.cache[key] = (prior, float(value))
        prior, value = self.cache[key]
        return prior.copy(), value

    def _expand(self, s):
        if self.game.is_terminal(s):
            return Node(s, [], np.zeros(self.game.action_size),
                        float(self.game.result(s)), terminal=True)
        prior, value = self._evaluate(s)
        return Node(s, self.game.legal_actions(s), prior, value)

    def _simulate(self, root):
        node, path = root, []
        while True:
            a = node.best_action(self.c_puct)
            path.append((node, a))
            child = node.children.get(a)
            if child is None:
                child = node.children[a] = self._expand(self.game.next_state(node.state, a))
                break
            if child.terminal:
                break
            node = child
        v = child.value
        for node, a in reversed(path):
            v = -v  # each step up the path changes the player to move
            node.N[a] += 1
            node.W[a] += v

    def search(self, s, noise=False):
        """Run the simulations and return the root node."""
        root = self._expand(s)
        if root.terminal:
            raise ValueError("cannot search a finished game")
        if noise:
            legal = np.flatnonzero(root.mask)
            root.P[legal] = ((1 - self.noise_frac) * root.P[legal] + self.noise_frac
                             * self.rng.dirichlet([self.noise_alpha] * len(legal)))
        for _ in range(self.sims):
            self._simulate(root)
        return root

    @staticmethod
    def pi(root):
        """Visit-count distribution over all actions (the training target)."""
        if root.N.sum() == 0:
            pi = np.zeros_like(root.P)
            pi[np.argmax(root.P)] = 1  # no search: the policy's top legal move
            return pi
        return root.N / root.N.sum()

    def choose(self, s, move_number=0, self_play=False):
        """Pick an action; returns (action, pi).

        Self-play adds root noise and samples from pi for the first sample_moves
        moves. Otherwise the most visited move is played.
        """
        root = self.search(s, noise=self_play)
        pi = self.pi(root)
        if self_play and move_number < self.sample_moves:
            return int(self.rng.choice(len(pi), p=pi)), pi
        return int(self.rng.choice(np.flatnonzero(pi == pi.max()))), pi


def mcts_player(game, net, **kwargs):
    """Evaluation player: no noise, always the most visited move."""
    mcts = MCTS(game, net, **kwargs)
    return lambda s: mcts.choose(s)[0]
