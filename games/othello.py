import numpy as np

from .base import Game

DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _shift(a, dr, dc):
    """Move a by (dr, dc), filling with False: out[r, c] = a[r - dr, c - dc]."""
    n = a.shape[0]
    out = np.zeros_like(a)
    out[max(dr, 0):n + min(dr, 0), max(dc, 0):n + min(dc, 0)] = \
        a[max(-dr, 0):n + min(-dr, 0), max(-dc, 0):n + min(-dc, 0)]
    return out


def _legal_mask(board):
    """Boolean board of the squares where the player to move (1) can play."""
    mine, theirs, empty = board == 1, board == -1, board == 0
    moves = np.zeros_like(mine)
    for dr, dc in DIRECTIONS:
        # opponent runs that start right next to one of my stones, grown to full length
        run = _shift(mine, dr, dc) & theirs
        while True:
            grown = run | (_shift(run, dr, dc) & theirs)
            if (grown == run).all():
                break
            run = grown
        moves |= _shift(run, dr, dc) & empty
    return moves


class Othello(Game):
    def __init__(self, size=6):
        if size < 4 or size % 2:
            raise ValueError("board size must be even and at least 4")
        self.size = size
        self.pass_action = size * size
        self.action_size = size * size + 1

    def initial_state(self):
        n, h = self.size, self.size // 2
        s = np.zeros((n, n), dtype=np.int8)
        s[h - 1, h] = s[h, h - 1] = 1
        s[h - 1, h - 1] = s[h, h] = -1
        return s

    def legal_actions(self, s):
        squares = np.flatnonzero(_legal_mask(s).ravel())
        if len(squares):
            return [int(a) for a in squares]
        # no move for me: pass, unless the opponent is stuck too and the game is over
        return [] if self.is_terminal(s) else [self.pass_action]

    def next_state(self, s, a):
        if a == self.pass_action:
            return -s
        n = self.size
        r, c = divmod(a, n)
        if s[r, c] != 0:
            raise ValueError(f"square {a} is occupied")
        t = s.copy()
        flipped = []
        for dr, dc in DIRECTIONS:
            line = []
            i, j = r + dr, c + dc
            while 0 <= i < n and 0 <= j < n and t[i, j] == -1:
                line.append((i, j))
                i, j = i + dr, j + dc
            if line and 0 <= i < n and 0 <= j < n and t[i, j] == 1:
                flipped += line
        if not flipped:
            raise ValueError(f"square {a} flips nothing")
        t[r, c] = 1
        for i, j in flipped:
            t[i, j] = 1
        return -t

    def is_terminal(self, s):
        return not _legal_mask(s).any() and not _legal_mask(-s).any()

    def result(self, s):
        return int(np.sign(s.sum(dtype=np.int32)))

    def render(self, s):
        n = self.size
        chars = {1: "X", -1: "O", 0: "."}
        header = "  " + " ".join("abcdefghijklmnopqrstuvwxyz"[:n])
        rows = [f"{i + 1:<2}" + " ".join(chars[v] for v in row) for i, row in enumerate(s)]
        return "\n".join([header] + rows)
