"""Self-play training loop.

    python train.py --game othello --size 6 --out-dir results/othello6_s0
"""
import argparse
import csv
import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from games import Othello, TicTacToe
from mcts import mcts_player
from net import Net, losses, policy_value
from players import (greedy_player, heuristic_player, match, minimax_player,
                     random_player)
from selfplay import generate

BATCH = 256
STEPS = 1000
LR = 1e-3
WEIGHT_DECAY = 1e-4
BUFFER_ITERS = 20

# game-specific defaults: self-play sims, iterations, games per iteration, sampled moves
DEFAULTS = {
    "tictactoe": dict(sims=25, iters=10, games=50, sample_moves=2),
    "othello": dict(sims=50, iters=50, games=100, sample_moves=8),
}
OPPONENTS = {
    "tictactoe": {"random": random_player, "minimax": minimax_player},
    "othello": {"random": random_player, "greedy": greedy_player,
                "heuristic": heuristic_player},
}
LOG_FIELDS = ["iter", "games", "examples", "policy_loss", "value_loss",
              "white_win_rate", "minutes"]


def make_game(name, size):
    return TicTacToe() if name == "tictactoe" else Othello(size)


def random_symmetry(planes, pi, n, rng):
    """Apply an independently drawn one of the 8 board symmetries to each example.

    Same ordering as Game.symmetries: index 2 * k + flip is k quarter turns, then
    optionally a mirror. Policy entries past the board squares (a pass) stay put.
    """
    sym = rng.integers(8, size=len(planes))
    board = pi[:, :n * n].reshape(-1, n, n)
    planes, board = planes.clone(), board.clone()
    for k in range(4):
        for flip in (0, 1):
            idx = torch.from_numpy(np.flatnonzero(sym == 2 * k + flip))
            if len(idx) == 0:
                continue
            p, q = torch.rot90(planes[idx], k, (2, 3)), torch.rot90(board[idx], k, (1, 2))
            if flip:
                p, q = p.flip(3), q.flip(2)
            planes[idx], board[idx] = p, q
    return planes, torch.cat([board.reshape(len(pi), -1), pi[:, n * n:]], dim=1)


class ReplayBuffer:
    """Examples from the most recent iterations, stored once and not augmented."""

    def __init__(self, game, max_iters=BUFFER_ITERS):
        self.game = game
        self.iters = deque(maxlen=max_iters)

    def add(self, planes, pi, z):
        self.iters.append(tuple(torch.from_numpy(x) for x in (planes, pi, z)))

    def __len__(self):
        return sum(len(z) for _, _, z in self.iters)

    def sample(self, batch, rng):
        planes, pi, z = (torch.cat(x) for x in zip(*self.iters))
        idx = torch.from_numpy(rng.integers(len(z), size=batch))
        p, q = random_symmetry(planes[idx], pi[idx], self.game.size, rng)
        return p, q, z[idx]


def train_steps(net, opt, buffer, steps, rng):
    """Run gradient steps on batches from the buffer; returns mean (policy, value) loss."""
    net.train()
    total = np.zeros(2)
    for _ in range(steps):
        planes, pi, z = buffer.sample(BATCH, rng)
        logits, value = net(planes)
        policy_loss, value_loss = losses(logits, value, pi, z)
        opt.zero_grad()
        (policy_loss + value_loss).backward()
        opt.step()
        total += [policy_loss.item(), value_loss.item()]
    return total / steps


def evaluate(game, net, sims, n_games, rng):
    """Play the network (search, no noise) against each baseline.

    Returns {opponent: (wins, draws, losses)}, with colours alternating.
    """
    me = mcts_player(game, policy_value(game, net), sims=sims, rng=rng)
    return {name: match(game, me, make(game, rng=rng), n_games)
            for name, make in OPPONENTS[type(game).__name__.lower()].items()}


def save_checkpoint(path, net, opt, buffer, it):
    state = {"net": net.state_dict(), "opt": opt.state_dict(), "iter": it,
             "buffer": list(buffer.iters)}
    torch.save(state, f"{path}.tmp")
    os.replace(f"{path}.tmp", path)  # a crash mid-save never corrupts the last one


def read_log(path, upto):
    """Rows of the CSV log up to iteration `upto`; later ones belong to a lost iteration."""
    if not path.exists():
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(f) if int(r["iter"]) <= upto]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", choices=list(DEFAULTS), required=True)
    p.add_argument("--size", type=int, default=6, help="Othello board size")
    p.add_argument("--iters", type=int, help="total iterations to reach")
    p.add_argument("--games", type=int, help="self-play games per iteration")
    p.add_argument("--sims", type=int, help="MCTS simulations per move")
    p.add_argument("--steps", type=int, default=STEPS, help="gradient steps per iteration")
    p.add_argument("--sample-moves", type=int,
                   help="moves sampled from visit counts before playing the most visited")
    p.add_argument("--noise-frac", type=float, default=0.25,
                   help="weight of Dirichlet noise in the root priors during self-play")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--keep-every", type=int, default=0,
                   help="also keep a copy of the network every N iterations (0 = never)")
    p.add_argument("--eval-games", type=int, default=100)
    p.add_argument("--eval-sims", type=int, default=50)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    for key, value in DEFAULTS[args.game].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    return args


def main(argv=None):
    args = parse_args(argv)
    game = make_game(args.game, args.size)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt, log_path = args.out_dir / "checkpoint.pt", args.out_dir / "log.csv"

    torch.manual_seed(args.seed)
    net = Net(game)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    buffer, start = ReplayBuffer(game), 0
    if args.resume and ckpt.exists():
        state = torch.load(ckpt)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        buffer.iters.extend(state["buffer"])
        start = state["iter"]
        print(f"resumed from iteration {start}")
    rows = read_log(log_path, start)

    for it in range(start + 1, args.iters + 1):
        t0 = time.time()
        # seeds depend on the iteration, so a resumed run continues the same stream
        planes, pi, z, firsts = generate(game, net, args.games, args.sims,
                                         args.sample_moves, [args.seed, it], args.workers,
                                         args.noise_frac)
        buffer.add(planes, pi, z)
        policy_loss, value_loss = train_steps(net, opt, buffer, args.steps,
                                              np.random.default_rng([args.seed, it, 1]))
        rows.append(dict(iter=it, games=args.games, examples=len(z),
                         policy_loss=f"{policy_loss:.4f}", value_loss=f"{value_loss:.4f}",
                         white_win_rate=f"{(firsts == -1).mean():.3f}",
                         minutes=f"{(time.time() - t0) / 60:.2f}"))
        print(" ".join(f"{k}={v}" for k, v in rows[-1].items()), flush=True)

        if args.keep_every and it % args.keep_every == 0:
            (args.out_dir / "snapshots").mkdir(exist_ok=True)
            torch.save({"net": net.state_dict(), "iter": it},
                       args.out_dir / "snapshots" / f"iter_{it:03d}.pt")

        if it % args.eval_every == 0:
            results = evaluate(game, net, args.eval_sims, args.eval_games,
                               np.random.default_rng([args.seed, it, 2]))
            with open(args.out_dir / "eval.csv", "a") as f:
                for name, (w, d, l) in results.items():
                    print(f"  eval vs {name}: {w}W {d}D {l}L", flush=True)
                    f.write(f"{it},{name},{w},{d},{l}\n")

        with open(log_path, "w", newline="") as f:
            writer = csv.DictWriter(f, LOG_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        save_checkpoint(ckpt, net, opt, buffer, it)


if __name__ == "__main__":
    main()
