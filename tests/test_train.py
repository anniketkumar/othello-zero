import csv

import numpy as np
import torch

import train
from games import Othello, TicTacToe
from mcts import MCTS
from net import Net, policy_value
from selfplay import generate, play_game


def tiny_mcts(game, seed=0):
    return MCTS(game, policy_value(game, Net(game)), sims=6, sample_moves=2,
                rng=np.random.default_rng(seed))


def test_selfplay_examples_are_consistent():
    game = TicTacToe()
    examples, first = play_game(game, tiny_mcts(game))
    planes, pi, z = (np.array(x) for x in zip(*examples))
    assert planes.shape[1:] == (3, 3, 3) and pi.shape[1:] == (9,)
    assert np.allclose(pi.sum(axis=1), 1)
    assert first == z[0]
    # no passes in tic-tac-toe, so the players alternate and z flips every move
    assert (z[1:] == -z[:-1]).all() or (z == 0).all()
    # the mover at the last position made the final move: a win for them, or a draw
    assert z[-1] in (1, 0)
    # pi puts no weight on occupied squares
    occupied = (planes[:, 0] + planes[:, 1]).reshape(len(z), 9) > 0
    assert (pi[occupied] == 0).all()


def test_selfplay_othello_examples():
    game = Othello(4)
    examples, first = play_game(game, tiny_mcts(game))
    planes, pi, z = (np.array(x) for x in zip(*examples))
    assert pi.shape[1] == game.action_size
    assert set(np.unique(z)) <= {-1, 0, 1}
    assert first == z[0]


def test_generate_in_process_and_with_workers():
    game = TicTacToe()
    net = Net(game)
    for workers in (1, 2):
        planes, pi, z, firsts = generate(game, net, 4, 4, 2, 0, workers)
        assert len(firsts) == 4
        assert len(planes) == len(pi) == len(z) > 4


def test_random_symmetry_matches_game_symmetries():
    game = Othello(6)
    rng = np.random.default_rng(0)
    planes = rng.random((40, 3, 6, 6)).astype(np.float32)
    pi = rng.random((40, 37)).astype(np.float32)
    p, q = train.random_symmetry(torch.from_numpy(planes), torch.from_numpy(pi), 6,
                                 np.random.default_rng(1))
    for i in range(40):
        variants = game.symmetries(planes[i], pi[i])
        assert any(np.array_equal(p[i].numpy(), vp) and np.array_equal(q[i].numpy(), vq)
                   for vp, vq in variants)


def test_buffer_keeps_only_recent_iterations():
    buffer = train.ReplayBuffer(TicTacToe(), max_iters=2)
    for i in range(3):
        buffer.add(np.full((5, 3, 3, 3), i, np.float32), np.ones((5, 9), np.float32),
                   np.zeros(5, np.float32))
    assert len(buffer) == 10
    planes, _, _ = buffer.sample(64, np.random.default_rng(0))
    assert set(planes.unique().tolist()) == {1.0, 2.0}


def run(tmp_path, iters, *extra):
    train.main(["--game", "tictactoe", "--iters", str(iters), "--games", "4", "--sims", "4",
                "--steps", "3", "--workers", "1", "--eval-every", "2", "--eval-games", "2",
                "--eval-sims", "4", "--out-dir", str(tmp_path), *extra])
    with open(tmp_path / "log.csv") as f:
        return list(csv.DictReader(f))


def test_checkpoint_and_resume(tmp_path):
    rows = run(tmp_path, 2)
    assert [r["iter"] for r in rows] == ["1", "2"]
    assert (tmp_path / "eval.csv").read_text().count("\n") == 2  # random and minimax
    state = torch.load(tmp_path / "checkpoint.pt")
    assert state["iter"] == 2 and len(state["buffer"]) == 2

    rows = run(tmp_path, 3, "--resume")
    assert [r["iter"] for r in rows] == ["1", "2", "3"]
    assert torch.load(tmp_path / "checkpoint.pt")["iter"] == 3
