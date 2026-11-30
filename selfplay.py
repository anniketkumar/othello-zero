"""Self-play game generation, optionally spread over worker processes."""
import multiprocessing as mp

import numpy as np
import torch

from mcts import MCTS
from net import Net, policy_value


def play_game(game, mcts):
    """Play one self-play game.

    Returns the examples (planes, pi, z) for every position, where z is the final
    result from the point of view of the player to move there, and the result for
    the player who moved first.
    """
    s, history = game.initial_state(), []
    while not game.is_terminal(s):
        a, pi = mcts.choose(s, len(history), self_play=True)
        history.append((game.encode(s), pi))
        s = game.next_state(s, a)
    result = game.result(s)  # for whoever would move next, i.e. same as mover n
    n = len(history)
    # the mover at position i is the mover at the end when n - i is even
    examples = [(planes, pi, result if (n - i) % 2 == 0 else -result)
                for i, (planes, pi) in enumerate(history)]
    return examples, examples[0][2]


def init_worker():
    torch.set_num_threads(1)


def _run(task):
    game, weights, n_games, sims, sample_moves, noise_frac, seed = task
    net = Net(game)
    net.load_state_dict(weights)
    mcts = MCTS(game, policy_value(game, net), sims=sims, sample_moves=sample_moves,
                noise_frac=noise_frac, rng=np.random.default_rng(seed))
    examples, firsts = [], []
    for _ in range(n_games):
        ex, first = play_game(game, mcts)
        examples += ex
        firsts.append(first)
    return examples, firsts


def generate(game, net, n_games, sims, sample_moves, seed, workers=4, noise_frac=0.25):
    """Self-play n_games with the current network.

    Returns arrays (planes, pi, z) over all positions and the first player's result
    in each game. With workers=1 everything runs in this process.
    """
    counts = [n_games // workers + (i < n_games % workers) for i in range(workers)]
    seeds = np.random.SeedSequence(seed).spawn(workers)
    weights = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    tasks = [(game, weights, c, sims, sample_moves, noise_frac, sd)
             for c, sd in zip(counts, seeds) if c]
    if workers == 1:
        results = [_run(tasks[0])]
    else:
        with mp.get_context("spawn").Pool(len(tasks), initializer=init_worker) as pool:
            results = pool.map(_run, tasks)
    examples = [ex for r, _ in results for ex in r]
    firsts = [f for _, fs in results for f in fs]
    planes, pi, z = (np.array(x, dtype=np.float32) for x in zip(*examples))
    return planes, pi, z, np.array(firsts)
