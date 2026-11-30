"""Splitting a fixed self-play budget: simulations per move against games per iteration.

Every configuration plays about the same number of simulations per iteration
(simulations x games = 5000) and takes the same number of gradient steps.

    python ablation.py train --root results/ablation --iters 30
    python ablation.py score --root results/ablation
    python ablation.py plot  --root results/ablation
"""
import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import evaluate  # noqa: E402
import train  # noqa: E402
from games import Othello  # noqa: E402
from selfplay import init_worker  # noqa: E402

CONFIGS = {"25x200": (25, 200), "50x100": (50, 100), "100x50": (100, 50)}  # (sims, games)
SEEDS = (0, 1, 2)
FIELDS = ["config", "seed", "iter", "opponent", "games", "wins", "draws", "losses"]
COLORS = {"25x200": "tab:blue", "50x100": "tab:orange", "100x50": "tab:green"}


def run_dir(root, config, seed):
    return root / config / f"seed{seed}"


def train_all(root, iters, workers, steps=train.STEPS):
    """Train every configuration for every seed, seed by seed. Safe to rerun: it resumes."""
    for seed in SEEDS:
        for config, (sims, games) in CONFIGS.items():
            train.main(["--game", "othello", "--size", "6", "--iters", str(iters),
                        "--games", str(games), "--sims", str(sims), "--seed", str(seed),
                        "--workers", str(workers), "--steps", str(steps), "--keep-every", "5",
                        "--eval-every", "1000000", "--resume",
                        "--out-dir", str(run_dir(root, config, seed))])


def score_tasks(root, done):
    """Snapshots still to score: all of them against the 4-ply heuristic, and the last
    one of each run against it again with more games and against the rollout player."""
    tasks = []
    for config in CONFIGS:
        for seed in SEEDS:
            snaps = sorted((run_dir(root, config, seed) / "snapshots").glob("iter_*.pt"))
            for i, path in enumerate(snaps):
                it = int(path.stem.split("_")[1])
                wanted = [("heuristic4", 100)]
                if i == len(snaps) - 1:
                    wanted += [("heuristic4", 200), ("rollout", 100)]
                for opponent, games in wanted:
                    if (config, seed, it, opponent, games) not in done:
                        tasks.append((config, seed, it, opponent, games, path))
    return tasks


def score(task):
    config, seed, it, opponent, games, path = task
    w, d, l = evaluate.play_pairing((Othello(6), path, opponent, 50, games, 4, [seed, it]))
    return dict(config=config, seed=seed, iter=it, opponent=opponent, games=games,
                wins=w, draws=d, losses=l)


def score_all(root, workers):
    """Score snapshots on the fixed opening set, appending each result as it finishes."""
    path = root / "scores.csv"
    rows = evaluate.read_csv(path) if path.exists() else []
    done = {(r["config"], int(r["seed"]), int(r["iter"]), r["opponent"], int(r["games"]))
            for r in rows}
    tasks = score_tasks(root, done)
    print(f"{len(tasks)} pairings to score")
    new = not path.exists()
    with open(path, "a", newline="") as f, \
            mp.get_context("spawn").Pool(workers, initializer=init_worker) as pool:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        for row in pool.imap_unordered(score, tasks):
            writer.writerow(row)
            f.flush()
            print(row, flush=True)


def points(row):
    """Score of a pairing in percent: a win is 1 and a draw 0.5."""
    return evaluate.score(int(row["wins"]), int(row["draws"]), int(row["losses"]))


def plot_all(root, fig_dir):
    rows = evaluate.read_csv(root / "scores.csv")
    fig_dir.mkdir(exist_ok=True)

    # learning curves: every seed as a thin line, the mean over seeds in bold
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for config, color in COLORS.items():
        curves = {}
        for r in rows:
            if r["config"] == config and r["opponent"] == "heuristic4" and r["games"] == "100":
                curves.setdefault(int(r["seed"]), {})[int(r["iter"])] = points(r)
        for seed, curve in curves.items():
            ax.plot(*zip(*sorted(curve.items())), color=color, alpha=0.3, linewidth=1)
        common = sorted(set.intersection(*(set(c) for c in curves.values())))
        ax.plot(common, [np.mean([c[i] for c in curves.values()]) for i in common],
                color=color, marker="o", label=f"{config.replace('x', ' sims x ')} games")
    ax.set(xlabel="training iteration", ylabel="score against 4-ply heuristic (%)",
           ylim=(0, 100),
           title="Splitting a fixed self-play budget (simulations during training)")
    ax.legend(title="simulations x games per iteration")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_budget_split_curves.png", dpi=150)

    # final strength: every seed as a dot, the mean as a bar
    final = {}
    for r in rows:
        if r["opponent"] == "heuristic4" and r["games"] == "200":
            final.setdefault(r["config"], {})[int(r["seed"])] = points(r)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for x, (config, color) in enumerate(COLORS.items()):
        scores = list(final.get(config, {}).values())
        ax.bar(x, np.mean(scores), color=color, alpha=0.4)
        ax.scatter([x] * len(scores), scores, color=color, zorder=3)
    ax.set_xticks(range(len(COLORS)), list(COLORS))
    ax.set(xlabel="simulations x games per iteration", ylim=(0, 100),
           ylabel="final score against 4-ply heuristic (%)",
           title="Final strength by budget split (dots = seeds)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_budget_split_final.png", dpi=150)

    summary(root, rows)


def summary(root, rows):
    """One line per configuration: time per iteration and the final scores of each seed."""
    out = []
    for config in CONFIGS:
        minutes = [float(r["minutes"]) for seed in SEEDS
                   for r in evaluate.read_csv(run_dir(root, config, seed) / "log.csv")]
        row = {"config": config, "minutes_per_iter": f"{np.mean(minutes):.2f}"}
        for opponent, games in (("heuristic4", "200"), ("rollout", "100")):
            s = [points(r) for r in rows if r["config"] == config
                 and r["opponent"] == opponent and r["games"] == games]
            row[f"{opponent}_seeds"] = " ".join(f"{x:.1f}" for x in s)
            row[f"{opponent}_mean"] = f"{np.mean(s):.1f}"
            row[f"{opponent}_range"] = f"{max(s) - min(s):.1f}"
        out.append(row)
    with open(root / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    for row in out:
        print(row)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "score", "plot"])
    p.add_argument("--root", type=Path, default=Path("results/ablation"))
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--steps", type=int, default=train.STEPS)
    p.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = p.parse_args(argv)
    if args.command == "train":
        train_all(args.root, args.iters, args.workers, args.steps)
    elif args.command == "score":
        score_all(args.root, args.workers)
    else:
        plot_all(args.root, args.fig_dir)


if __name__ == "__main__":
    main()
