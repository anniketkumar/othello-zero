import evaluate
import train


def test_figures_and_ablation(tmp_path):
    out = tmp_path / "run"
    train.main(["--game", "tictactoe", "--iters", "2", "--games", "4", "--sims", "4",
                "--steps", "3", "--workers", "1", "--eval-every", "2", "--eval-games", "2",
                "--eval-sims", "4", "--out-dir", str(out)])
    evaluate.SIMS = (0, 4)
    evaluate.main(["--game", "tictactoe", "--out-dir", str(out), "--fig-dir", str(tmp_path / "figs"),
                   "--opponent", "random", "--games", "4", "--workers", "2"])
    for name in ("fig1_learning_curve", "fig2_search_ablation", "fig3_white_win_rate"):
        assert (tmp_path / "figs" / f"{name}.png").stat().st_size > 0
    rows = evaluate.read_csv(out / "ablation.csv")
    assert [r["sims"] for r in rows] == ["0", "4"]
    assert all(sum(int(r[k]) for k in ("wins", "draws", "losses")) == 4 for r in rows)
    rows = evaluate.read_csv(out / "strength.csv")
    assert [r["opponent"] for r in rows] == ["random", "minimax"]


def test_score():
    assert evaluate.score(3, 2, 5) == 40.0
