import csv

import ablation


def fake_scores(root):
    """Scores shaped like score_all's output, for every config, seed and snapshot."""
    rows = []
    for config in ablation.CONFIGS:
        for seed in ablation.SEEDS:
            rows.append(dict(config=config, seed=seed, iter=5, opponent="heuristic4",
                             games=100, wins=50, draws=0, losses=50))
            rows.append(dict(config=config, seed=seed, iter=5, opponent="heuristic4",
                             games=200, wins=120, draws=0, losses=80))
            rows.append(dict(config=config, seed=seed, iter=5, opponent="rollout",
                             games=100, wins=90, draws=0, losses=10))
    with open(root / "scores.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, ablation.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_train_score_selection_and_plots(tmp_path, monkeypatch):
    monkeypatch.setattr(ablation, "CONFIGS", {"25x200": (2, 2), "50x100": (3, 2), "100x50": (2, 3)})
    ablation.train_all(tmp_path, iters=5, workers=1, steps=2)
    ablation.train_all(tmp_path, iters=5, workers=1, steps=2)  # rerun: nothing to redo
    assert (ablation.run_dir(tmp_path, "50x100", 2) / "snapshots" / "iter_005.pt").exists()

    tasks = ablation.score_tasks(tmp_path, done=set())
    assert len(tasks) == 3 * 3 * 3  # per run: 100 and 200 games vs heuristic4, rollout
    done = {(c, s, i, o, g) for c, s, i, o, g, _ in tasks}
    assert ablation.score_tasks(tmp_path, done) == []

    fake_scores(tmp_path)
    ablation.plot_all(tmp_path, tmp_path / "figs")
    assert (tmp_path / "figs" / "fig4_budget_split_curves.png").exists()
    assert (tmp_path / "figs" / "fig5_budget_split_final.png").exists()
    rows = list(csv.DictReader(open(tmp_path / "summary.csv")))
    assert [r["heuristic4_mean"] for r in rows] == ["60.0"] * 3
