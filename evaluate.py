"""Evaluation of a training run: learning curve, search ablation, strength against
every baseline and white's edge.

    python evaluate.py --game othello --size 6 --out-dir results/othello6_s0

Reads log.csv and eval.csv written by train.py, plays the final checkpoint against a
baselines (from varied openings), and saves three figures and CSV tables.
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

from mcts import mcts_player  # noqa: E402
from net import Net, policy_value  # noqa: E402
from players import heuristic_player, match, rollout_player  # noqa: E402
from selfplay import init_worker  # noqa: E402
from train import OPPONENTS, make_game  # noqa: E402

SIMS = (0, 10, 50, 200)
OPENING_SEED = 1234  # the same set of random openings for every pairing


def read_csv(path, fieldnames=None):
    with open(path) as f:
        return list(csv.DictReader(f, fieldnames))


def score(wins, draws, losses):
    """Percentage of the available points won, a draw counting half."""
    return 100 * (wins + draws / 2) / (wins + draws + losses)


# baselines beyond the ones train.py reports on: deeper search, and search without a network
EXTRA_OPPONENTS = {
    "othello": {"heuristic4": lambda g, rng: heuristic_player(g, depth=4, rng=rng),
                "rollout": lambda g, rng: rollout_player(g, sims=200, rng=rng)},
}


def opponents(game):
    name = type(game).__name__.lower()
    return {**OPPONENTS[name], **EXTRA_OPPONENTS.get(name, {})}


def play_pairing(task):
    """One pairing of the final network against a baseline: (wins, draws, losses)."""
    game, ckpt, opponent, sims, n_games, opening_plies, seed = task
    net = Net(game)
    net.load_state_dict(torch.load(ckpt)["net"])
    rng = np.random.default_rng(seed)
    me = mcts_player(game, policy_value(game, net), sims=sims, rng=rng)
    return match(game, me, opponents(game)[opponent](game, rng=rng), n_games,
                 opening_plies, np.random.default_rng(OPENING_SEED))


def run_pairings(game, ckpt, pairings, n_games, opening_plies, workers, seed):
    """pairings: list of (opponent, simulations). Returns the results in the same order."""
    tasks = [(game, ckpt, opp, sims, n_games, opening_plies, [seed, i])
             for i, (opp, sims) in enumerate(pairings)]
    with mp.get_context("spawn").Pool(min(workers, len(tasks)), initializer=init_worker) as pool:
        return pool.map(play_pairing, tasks)


def plot_learning_curve(rows, path):
    """rows: iter, opponent, wins, draws, losses; a later row replaces an earlier duplicate."""
    latest = {(int(r["iter"]), r["opponent"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in dict.fromkeys(opp for _, opp in latest):
        pts = sorted((it, score(*(int(r[k]) for k in ("wins", "draws", "losses"))))
                     for (it, opp), r in latest.items() if opp == name)
        ax.plot(*zip(*pts), marker="o", label=name)
    ax.set(xlabel="iteration", ylabel="score against opponent (%)", ylim=(0, 100),
           title="Learning curve (win = 1, draw = 0.5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_ablation(results, opponent, path):
    """results: {simulations: (wins, draws, losses)}."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([str(s) for s in results], [score(*r) for r in results.values()])
    ax.set(xlabel="simulations per move (0 = raw policy)", ylabel=f"score against {opponent} (%)",
           ylim=(0, 100), title="What search adds")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def plot_white(rows, path):
    iters = [int(r["iter"]) for r in rows]
    rate = [100 * float(r["white_win_rate"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(iters, rate, marker=".")
    ax.axhline(50, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="iteration", ylabel="second player wins (%)", ylim=(0, 100),
           title="Second player's win rate in self-play")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", choices=list(OPPONENTS), required=True)
    p.add_argument("--size", type=int, default=6)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fig-dir", type=Path, default=Path("figures"))
    p.add_argument("--opponent", default="heuristic", help="baseline for the search ablation")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--opening-plies", type=int, default=4,
                   help="random moves at the start of each pair of games (0 for none)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    game = make_game(args.game, args.size)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(read_csv(args.out_dir / "eval.csv", ["iter", "opponent", "wins", "draws", "losses"]), args.fig_dir / "fig1_learning_curve.png")
    plot_white(read_csv(args.out_dir / "log.csv"), args.fig_dir / "fig3_white_win_rate.png")

    ckpt = args.out_dir / "checkpoint.pt"
    results = dict(zip(SIMS, run_pairings(game, ckpt, [(args.opponent, n) for n in SIMS],
                                          args.games, args.opening_plies, args.workers, args.seed)))
    with open(args.out_dir / "ablation.csv", "w") as f:
        f.write("sims,wins,draws,losses\n")
        for sims, (w, d, l) in results.items():
            print(f"{sims:>4} sims vs {args.opponent}: {w}W {d}D {l}L")
            f.write(f"{sims},{w},{d},{l}\n")
    plot_ablation(results, args.opponent, args.fig_dir / "fig2_search_ablation.png")

    # final network (50 simulations) against every baseline
    names = list(opponents(game))
    table = run_pairings(game, ckpt, [(name, 50) for name in names], args.games,
                         args.opening_plies, args.workers, args.seed + 1)
    with open(args.out_dir / "strength.csv", "w") as f:
        f.write("opponent,wins,draws,losses\n")
        for name, (w, d, l) in zip(names, table):
            print(f"vs {name}: {w}W {d}D {l}L")
            f.write(f"{name},{w},{d},{l}\n")


if __name__ == "__main__":
    main()
