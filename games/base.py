from abc import ABC, abstractmethod

import numpy as np


class Game(ABC):
    """Two-player, zero-sum, perfect-information board game.

    States are numpy int8 boards of shape (size, size), always seen from the
    player to move: 1 is one of their stones, -1 is an opponent stone, 0 is empty.
    Actions are ints; the first size*size ids are board squares (row * size + col)
    and any extra ids (e.g. Othello's pass) come after them.
    """

    size: int
    action_size: int

    @abstractmethod
    def initial_state(self):
        """Starting position."""

    @abstractmethod
    def legal_actions(self, s):
        """List of legal action ids (empty at a terminal state)."""

    @abstractmethod
    def next_state(self, s, a):
        """State after playing a, from the next player's point of view."""

    @abstractmethod
    def is_terminal(self, s):
        """True if the game is over."""

    @abstractmethod
    def result(self, s):
        """Outcome at a terminal state for the player to move: +1, 0 or -1."""

    @abstractmethod
    def render(self, s):
        """Text drawing of the board."""

    def encode(self, s):
        """Network input: planes of my stones, opponent stones and legal squares."""
        legal = np.zeros(self.size * self.size, dtype=np.float32)
        squares = [a for a in self.legal_actions(s) if a < self.size * self.size]
        legal[squares] = 1
        return np.stack([
            (s == 1).astype(np.float32),
            (s == -1).astype(np.float32),
            legal.reshape(self.size, self.size),
        ])

    def symmetries(self, planes, pi):
        """The 8 rotations/reflections of a training example.

        planes has shape (3, size, size) and pi has length action_size. Entries of
        pi past the board squares (such as a pass) are carried over unchanged.
        """
        n = self.size
        board_pi = np.asarray(pi[:n * n]).reshape(n, n)
        extra = np.asarray(pi[n * n:])
        out = []
        for k in range(4):
            for flip in (False, True):
                p = np.rot90(planes, k, axes=(1, 2))
                q = np.rot90(board_pi, k)
                if flip:
                    p = p[:, :, ::-1]
                    q = q[:, ::-1]
                out.append((np.ascontiguousarray(p),
                            np.concatenate([q.ravel(), extra])))
        return out
