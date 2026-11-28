"""Policy/value network."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(c_in, c_out, kernel):
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU())


class Net(nn.Module):
    """Convolutional trunk with a policy head (action_size logits) and a tanh value head."""

    def __init__(self, game, channels=64, layers=4):
        super().__init__()
        n = game.size
        self.trunk = nn.Sequential(conv_bn(3, channels, 3),
                                   *[conv_bn(channels, channels, 3) for _ in range(layers - 1)])
        self.policy_conv = conv_bn(channels, 2, 1)
        self.policy_fc = nn.Linear(2 * n * n, game.action_size)
        self.value_conv = conv_bn(channels, 1, 1)
        self.value_fc1 = nn.Linear(n * n, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        h = self.trunk(x)
        logits = self.policy_fc(self.policy_conv(h).flatten(1))
        v = F.relu(self.value_fc1(self.value_conv(h).flatten(1)))
        return logits, torch.tanh(self.value_fc2(v)).squeeze(1)


def losses(logits, value, pi, z):
    """Policy cross-entropy against the search distribution, and squared value error."""
    policy_loss = -(pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    value_loss = F.mse_loss(value, z)
    return policy_loss, value_loss


def policy_value(game, net):
    """Adapt a Net to the callable MCTS expects: state -> (logits, value)."""
    def evaluate(s):
        net.eval()
        with torch.no_grad():
            logits, value = net(torch.from_numpy(game.encode(s))[None])
        return logits[0].numpy(), value.item()
    return evaluate
