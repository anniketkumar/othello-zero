"""Exact solution of 4x4 Othello, and how close a trained network gets to it.

Small enough to search completely (about 60,000 positions), so every move can be
judged against perfect play. A move is optimal if it keeps the best result the
player to move can force (win, draw or loss).

    python exact.py --root results/exact4
"""
import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from games import Othello  # noqa: E402
from mcts import mcts_player  # noqa: E402
from net import Net, policy_value  # noqa: E402
from players import match  # noqa: E402
from selfplay import init_worker  # noqa: E402

SEEDS = (0, 1, 2)
POSITIONS = 1000   # decisive positions sampled for the optimal-move rate
GAMES = 100        # games against the perfect player


class Solver:
    """Game-theoretic value of every position of a small game, found by full search."""

    def __init__(self, game):
        self.game = game
        self.cache = {}
        self.value(game.initial_state())

    def value(self, s):
        """Best result (+1, 0, -1) the player to move can force."""
        key = s.tobytes()
        if key not in self.cache:
            g = self.game
            if g.is_terminal(s):
                self.cache[key] = g.result(s)
            else:
                self.cache[key] = max(-self.value(g.next_state(s, a)) for a in g.legal_actions(s))
        return self.cache[key]

    def optimal_actions(self, s):
        best = self.value(s)
        return [a for a in self.game.legal_actions(s)
                if -self.value(self.game.next_state(s, a)) == best]

    def decisive_positions(self):
        """Positions where at least one legal move throws away the best result."""
        states = (np.frombuffer(k, dtype=np.int8).reshape(self.game.size, -1)
                  for k in self.cache)
        return [s for s in states if not self.game.is_terminal(s)
                and len(self.optimal_actions(s)) < len(self.game.legal_actions(s))]


def perfect_player(solver, rng):
    """Plays a random optimal move."""
    return lambda s: int(rng.choice(solver.optimal_actions(s)))


def optimal_rate(solver, player, positions):
    return float(np.mean([player(s) in solver.optimal_actions(s) for s in positions]))


def evaluate_snapshot(task):
    """Optimal-move rate (raw policy and 50-simulation search) and record against perfect
    play, for one saved network."""
    config, seed, it, path = task
    game = Othello(4)
    solver = Solver(game)
    net = Net(game)
    net.load_state_dict(torch.load(path)["net"])
    rng = np.random.default_rng(seed)
    positions = solver.decisive_positions()
    positions = [positions[i] for i in
                 np.random.default_rng(0).choice(len(positions), POSITIONS, replace=False)]
    row = dict(seed=seed, iter=it)
    for name, sims in (("raw", 0), ("search", 50)):
        player = mcts_player(game, policy_value(game, net), sims=sims, rng=rng)
        row[f"optimal_{name}"] = optimal_rate(solver, player, positions)
    player = mcts_player(game, policy_value(game, net), sims=50, rng=rng)
    row["w"], row["d"], row["l"] = match(game, player, perfect_player(solver, rng), GAMES)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "score"])
    p.add_argument("--root", type=Path, default=Path("results/exact4"))
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = p.parse_args()

    if args.command == "train":
        import train
        for seed in SEEDS:
            train.main(["--game", "othello", "--size", "4", "--iters", str(args.iters),
                        "--games", "100", "--sims", "50", "--sample-moves", "4",
                        "--seed", str(seed), "--workers", str(args.workers),
                        "--keep-every", "5", "--eval-every", "1000000", "--resume",
                        "--out-dir", str(args.root / f"seed{seed}")])
        return

    solver = Solver(Othello(4))
    print(f"{len(solver.cache)} positions; first player's best result: "
          f"{solver.value(solver.game.initial_state())}; "
          f"{len(solver.decisive_positions())} decisive positions")
    tasks = [("net", seed, int(path.stem.split("_")[1]), path) for seed in SEEDS
             for path in sorted((args.root / f"seed{seed}" / "snapshots").glob("iter_*.pt"))]
    with mp.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
        rows = pool.map(evaluate_snapshot, tasks)
    with open(args.root / "exact.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        for r in rows:
            print(r)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, color, label in (("optimal_search", "tab:orange", "50 simulations"),
                              ("optimal_raw", "tab:blue", "raw policy")):
        for seed in SEEDS:
            pts = [(r["iter"], 100 * r[key]) for r in rows if r["seed"] == seed]
            ax.plot(*zip(*pts), color=color, alpha=0.3, linewidth=1)
        its = sorted({r["iter"] for r in rows})
        ax.plot(its, [100 * np.mean([r[key] for r in rows if r["iter"] == i]) for i in its],
                color=color, marker="o", label=label)
    ax.set(xlabel="training iteration", ylabel="moves matching perfect play (%)",
           ylim=(0, 100), title="4x4 Othello: moves that keep the best result")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.fig_dir / "fig8_exact_4x4.png", dpi=150)


if __name__ == "__main__":
    main()
