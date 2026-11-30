"""Two self-play ablations on 6x6 Othello, each with 3 seeds.

budget: how to split a fixed amount of self-play (simulations x games = 5000 per
        iteration) between simulations per move and games per iteration.
noise:  how much Dirichlet noise to mix into the root priors during self-play, at
        50 simulations x 100 games.

Every run takes the same number of gradient steps per iteration.

    python ablation.py train --experiment budget --iters 30
    python ablation.py score --experiment budget
    python ablation.py plot  --experiment budget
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

# configuration name -> (simulations, games per iteration, root noise weight)
EXPERIMENTS = {
    "budget": {
        "25x200": (25, 200, 0.25), "50x100": (50, 100, 0.25), "100x50": (100, 50, 0.25)},
    "noise": {
        "noise0.0": (50, 100, 0.0), "noise0.25": (50, 100, 0.25), "noise0.5": (50, 100, 0.5)},
}
# how the plots name an experiment: legend title, title, x label, figure file prefixes
LABELS = {
    "budget": ("simulations x games per iteration",
               "Splitting a fixed self-play budget (simulations during training)",
               "simulations x games per iteration", ("fig4_budget_split", "fig5_budget_split")),
    "noise": ("root noise weight",
              "Root noise during self-play (50 simulations x 100 games)",
              "root noise weight in self-play", ("fig6_root_noise", "fig7_root_noise")),
}
ROOTS = {"budget": Path("results/ablation"), "noise": Path("results/noise")}
SEEDS = (0, 1, 2)
FIELDS = ["config", "seed", "iter", "opponent", "games", "wins", "draws", "losses"]
PALETTE = ["tab:blue", "tab:orange", "tab:green"]


def colors(configs):
    return dict(zip(configs, PALETTE))


def display(experiment, config):
    """Legend text for a configuration."""
    if experiment == "budget":
        sims, games, _ = EXPERIMENTS[experiment][config]
        return f"{sims} sims x {games} games"
    return f"noise {EXPERIMENTS[experiment][config][2]}"


def run_dir(root, config, seed):
    return root / config / f"seed{seed}"


def train_all(experiment, iters, workers, steps=train.STEPS, root=None):
    """Train every configuration for every seed, seed by seed. Safe to rerun: it resumes."""
    root = root or ROOTS[experiment]
    for seed in SEEDS:
        for config, (sims, games, noise) in EXPERIMENTS[experiment].items():
            train.main(["--game", "othello", "--size", "6", "--iters", str(iters),
                        "--games", str(games), "--sims", str(sims), "--noise-frac", str(noise),
                        "--seed", str(seed), "--workers", str(workers), "--steps", str(steps),
                        "--keep-every", "5", "--eval-every", "1000000", "--resume",
                        "--out-dir", str(run_dir(root, config, seed))])


def score_tasks(root, configs, done):
    """Snapshots still to score: all of them against the 4-ply heuristic, and the last
    one of each run against it again with more games and against the rollout player."""
    tasks = []
    for config in configs:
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


def score_all(experiment, workers, root=None):
    """Score snapshots on the fixed opening set, appending each result as it finishes."""
    root = root or ROOTS[experiment]
    path = root / "scores.csv"
    rows = evaluate.read_csv(path) if path.exists() else []
    done = {(r["config"], int(r["seed"]), int(r["iter"]), r["opponent"], int(r["games"]))
            for r in rows}
    tasks = score_tasks(root, EXPERIMENTS[experiment], done)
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


def plot_all(experiment, fig_dir, root=None):
    root = root or ROOTS[experiment]
    configs = EXPERIMENTS[experiment]
    legend_title, title, xlabel, (curves_name, final_name) = LABELS[experiment]
    palette = colors(configs)
    rows = evaluate.read_csv(root / "scores.csv")
    fig_dir.mkdir(exist_ok=True)

    # learning curves: every seed as a thin line, the mean over seeds in bold
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for config, color in palette.items():
        curves = {}
        for r in rows:
            if r["config"] == config and r["opponent"] == "heuristic4" and r["games"] == "100":
                curves.setdefault(int(r["seed"]), {})[int(r["iter"])] = points(r)
        for seed, curve in curves.items():
            ax.plot(*zip(*sorted(curve.items())), color=color, alpha=0.3, linewidth=1)
        common = sorted(set.intersection(*(set(c) for c in curves.values())))
        ax.plot(common, [np.mean([c[i] for c in curves.values()]) for i in common],
                color=color, marker="o", label=display(experiment, config))
    ax.set(xlabel="training iteration", ylabel="score against 4-ply heuristic (%)",
           ylim=(0, 100), title=title)
    ax.legend(title=legend_title)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{curves_name}_curves.png", dpi=150)

    # final strength: every seed as a dot, the mean as a bar
    final = {}
    for r in rows:
        if r["opponent"] == "heuristic4" and r["games"] == "200":
            final.setdefault(r["config"], {})[int(r["seed"])] = points(r)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for x, (config, color) in enumerate(palette.items()):
        scores = list(final.get(config, {}).values())
        ax.bar(x, np.mean(scores), color=color, alpha=0.4)
        ax.scatter([x] * len(scores), scores, color=color, zorder=3)
    ax.set_xticks(range(len(palette)), [display(experiment, c) for c in palette])
    ax.set(xlabel=xlabel, ylim=(0, 100), ylabel="final score against 4-ply heuristic (%)",
           title="Final strength (dots = seeds)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{final_name}_final.png", dpi=150)

    summary(root, configs, rows)


def summary(root, configs, rows):
    """One line per configuration: time per iteration and the final scores of each seed."""
    out = []
    for config in configs:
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
    p.add_argument("--experiment", choices=list(EXPERIMENTS), required=True)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--steps", type=int, default=train.STEPS)
    p.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = p.parse_args(argv)
    if args.command == "train":
        train_all(args.experiment, args.iters, args.workers, args.steps)
    elif args.command == "score":
        score_all(args.experiment, args.workers)
    else:
        plot_all(args.experiment, args.fig_dir)


if __name__ == "__main__":
    main()
