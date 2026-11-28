import numpy as np
import torch

from games import Othello, TicTacToe
from mcts import MCTS
from net import Net, losses, policy_value


def test_output_shapes():
    for game in (TicTacToe(), Othello(6)):
        logits, value = Net(game)(torch.zeros(5, 3, game.size, game.size))
        assert logits.shape == (5, game.action_size)
        assert value.shape == (5,)
        assert (value.abs() <= 1).all()


def test_policy_value_wrapper():
    game = Othello(6)
    net = Net(game)
    net.train()
    logits, value = policy_value(game, net)(game.initial_state())
    assert logits.shape == (game.action_size,)
    assert isinstance(value, float)
    assert not net.training


def test_works_inside_mcts():
    game = Othello(6)
    mcts = MCTS(game, policy_value(game, Net(game)), sims=8, rng=np.random.default_rng(0))
    a, pi = mcts.choose(game.initial_state(), self_play=True)
    assert a in game.legal_actions(game.initial_state())
    assert np.isclose(pi.sum(), 1)


def test_losses_vanish_for_perfect_prediction():
    pi = torch.tensor([[1.0, 0.0, 0.0]])
    logits = torch.tensor([[50.0, 0.0, 0.0]])
    policy_loss, value_loss = losses(logits, torch.tensor([0.5]), pi, torch.tensor([0.5]))
    assert policy_loss.item() < 1e-6 and value_loss.item() == 0
