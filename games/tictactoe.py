import numpy as np

from .base import Game

LINES = np.array([
    [0, 1, 2], [3, 4, 5], [6, 7, 8],
    [0, 3, 6], [1, 4, 7], [2, 5, 8],
    [0, 4, 8], [2, 4, 6],
])


class TicTacToe(Game):
    size = 3
    action_size = 9

    def initial_state(self):
        return np.zeros((3, 3), dtype=np.int8)

    def _line_sums(self, s):
        return s.ravel()[LINES].sum(axis=1)

    def legal_actions(self, s):
        if self.is_terminal(s):
            return []
        return [int(a) for a in np.flatnonzero(s.ravel() == 0)]

    def next_state(self, s, a):
        if s.flat[a] != 0:
            raise ValueError(f"square {a} is taken")
        t = s.copy()
        t.flat[a] = 1
        return -t

    def is_terminal(self, s):
        sums = self._line_sums(s)
        return bool((np.abs(sums) == 3).any() or (s != 0).all())

    def result(self, s):
        sums = self._line_sums(s)
        if (sums == 3).any():
            return 1
        if (sums == -3).any():
            return -1
        return 0

    def render(self, s):
        chars = {1: "X", -1: "O", 0: "."}
        return "\n".join(" ".join(chars[v] for v in row) for row in s)
