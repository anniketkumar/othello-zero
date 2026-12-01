# othello-zero

Self-play reinforcement learning for Othello and tic-tac-toe, in the style of AlphaZero.
A small convolutional network is trained from scratch, with no human games, on the
positions produced by Monte Carlo tree search playing against itself. Everything runs
on a CPU with PyTorch and NumPy.

This project was built with the help of an AI coding assistant (Claude, by Anthropic);
the author directed and reviewed the work.

## Quick start

```
pip install -r requirements.txt
python -m pytest
python train.py --game tictactoe --out-dir results/ttt_s0   # about 3 minutes
python play.py --game tictactoe --checkpoint results/ttt_s0/checkpoint.pt
```

## Usage

Train (tic-tac-toe takes about three minutes, 6x6 Othello about an hour on four cores):

```
python train.py --game tictactoe --out-dir results/ttt_s0
python train.py --game othello --size 6 --out-dir results/othello6_s0
```

Each iteration plays self-play games, adds them to a replay buffer of the last 20
iterations, trains for 1000 steps and saves `checkpoint.pt`. `--resume` continues from
that checkpoint. The run also writes `log.csv` (one row per iteration) and, every 5
iterations, `eval.csv` (results against the baseline players). See `python train.py -h`
for the other options.

Evaluate a finished run (learning curve, effect of search, second player's win rate):

```
python evaluate.py --game othello --size 6 --out-dir results/othello6_s0
```

Play against a checkpoint (moves like `d3`, you are X and move first):

```
python play.py --game othello --size 6 --checkpoint results/othello6_s0/checkpoint.pt
```

## Layout

| File | Contents |
|---|---|
| `games/` | game interface, tic-tac-toe and Othello (any even board size) |
| `mcts.py` | tree search guided by the network's policy and value |
| `net.py` | policy/value network and its loss |
| `selfplay.py` | self-play games, optionally across worker processes |
| `train.py` | training loop and command-line flags |
| `players.py` | baselines: random, greedy, heuristic, minimax |
| `evaluate.py` | match results and figures |
| `play.py` | terminal play against a checkpoint |
| `ablation.py` | the self-play budget and root noise experiments |
| `exact.py` | exact solution of 4x4 Othello and comparison with a network |

## Results

Settings: 6x6 Othello, 50 iterations of 100 self-play games, 50 simulations per move,
seed 0. In matches the network uses 50 simulations, no noise and the most visited move.
Each pair of games starts from the same 4 random moves, played once with each colour,
so the games are varied. 100 games per opponent.

| Opponent | Wins | Draws | Losses |
|---|---|---|---|
| random | 100 | 0 | 0 |
| greedy | 100 | 0 | 0 |
| heuristic (2-ply) | 98 | 0 | 2 |
| heuristic (4-ply) | 86 | 4 | 10 |
| MCTS with random playouts, 200 simulations, no network | 94 | 1 | 5 |

The heuristic is an alpha-beta search on corner, edge and mobility scores. The
tic-tac-toe network draws every game against minimax and never loses to random. All
Othello numbers come from a single training run (one seed).

The learning curve below comes from the evaluation that train.py runs every 5
iterations, which starts every game from the initial position.

![Learning curve](figures/fig1_learning_curve.png)

Search matters. Against the 4-ply heuristic the same network scores 61, 69, 83 and 94
wins out of 100 with 0, 10, 50 and 200 simulations per move (0 means the raw policy).

![Search ablation](figures/fig2_search_ablation.png)

The second player's win rate in self-play hovers around 50% (0.54 at the end).

![Second player win rate](figures/fig3_white_win_rate.png)

## Splitting a fixed self-play budget

How should a fixed amount of self-play be split between simulations per move and games
per iteration? Each configuration spends simulations x games = 5000 per iteration and
takes the same 1000 gradient steps, so the larger the number of games, the more
training positions per iteration (about 6500, 3300 and 1600) and the fewer times each is
reused. Everything else matches the main run (6x6, replay buffer of the last 20
iterations). Each configuration was trained for 30 iterations with 3 seeds (0, 1, 2).
This varies the simulations used during self-play, unlike the search figure above,
which varies the simulations used when playing a match.

Main metric: the final network's score (a win is 1, a draw 0.5) against the 4-ply
heuristic over 200 games from a fixed set of openings. A difference is only counted as
real if the gap between two means is larger than the range between seeds.

| Simulations x games | Final score, one value per seed | Mean | Seed range | Minutes per iteration |
|---|---|---|---|---|
| 25 x 200 | 86.2, 85.5, 83.5 | 85.1 | 2.8 | 1.07 |
| 50 x 100 | 86.0, 88.8, 85.5 | 86.8 | 3.2 | 0.91 |
| 100 x 50 | 78.8, 80.2, 80.0 | 79.7 | 1.5 | 0.89 |

100 x 50 is clearly worse: its gap to either of the others (5 to 7 points) is larger
than any seed range. 25 x 200 and 50 x 100 cannot be told apart (a gap of 1.7). Against
the rollout player (100 games each) the means are 89.8, 88.5 and 85.3 with seed ranges up
to 10 points, so nothing separates the configurations there.

![Final strength by budget split](figures/fig5_budget_split_final.png)

Early in training the order is the same: after 5 iterations 25 x 200 scores about 61,
50 x 100 about 54 and 100 x 50 about 43. 100 x 50 does not close the gap by iteration 30.
With only 1600 new positions per iteration and the same number of gradient steps, it
reuses each position far more often, so more simulations per move may be buying cleaner
targets at the cost of too little data. These runs cannot separate that from the effect
of search itself. They are also short (30 iterations), and the openings are shared by
every pairing, so the seed ranges are probably a little optimistic.

![Learning curves by budget split](figures/fig4_budget_split_curves.png)

## Root noise in self-play

Same setup (50 simulations x 100 games, 30 iterations, 3 seeds, same metric and rule),
varying the weight of the Dirichlet noise mixed into the root priors during self-play
(concentration 1.0). With noise off, the first 8 moves are still sampled in proportion to
visit counts. The 0.25 runs are the 50 x 100 runs from the previous section.

| Noise weight | Final score, one value per seed | Mean | Seed range | Minutes per iteration |
|---|---|---|---|---|
| 0.0 (off) | 85.0, 78.5, 81.2 | 81.6 | 6.5 | 0.76 |
| 0.25 | 86.0, 88.8, 85.5 | 86.8 | 3.2 | 0.91 |
| 0.5 | 83.2, 85.0, 84.5 | 84.2 | 1.8 | 0.78 |

No gap is larger than the seed ranges (the largest, off against 0.25, is 5.2 against a range
of 6.5), so these runs do not show that the noise setting matters. If anything, noise off
is the weakest and 0.25 the strongest, but that is within the spread. The 0.25 runs were
timed at a different time from the others, so the minutes column should not be compared
across rows. Against the rollout player the means are 87.3, 88.5 and 90.5, again inside
the seed ranges.

![Final strength by noise weight](figures/fig7_root_noise_final.png)
![Learning curves by noise weight](figures/fig6_root_noise_curves.png)

## Comparison with exact play on 4x4

A 4x4 board is small enough to search completely: 58,533 positions, solved in seconds,
and the first player loses with perfect play. `exact.py` uses this to judge every move of
a trained network. A move is optimal if it keeps the best result the player to move can
force. The score is the share of optimal moves over 1,000 positions sampled from the
7,912 where some move gives up the best result (positions reachable by any legal play,
not only by good play). Networks were trained for 30 iterations of 100 games (50
simulations, 3 seeds).

| Network | After 5 iterations | After 30 iterations (one value per seed) |
|---|---|---|
| with 50 simulations | 97.8 to 98.4% | 97.9, 98.4, 97.3% |
| raw policy only | 59.0 to 61.6% | 62.0, 66.8, 63.7% |

Against a player that picks randomly among optimal moves, every saved network wins all 50
games as the second player and loses all 50 as the first, which is what perfect play
gives. Most of the accuracy comes from the search: with 50 simulations the search
covers a large part of a 4x4 game by itself, so the search-based figure says little about
what the network has learned, and the raw policy figure (about 60 to 67%, flat from the
first saved network) says more. The raw policy does not improve between iterations 5 and
30.

![Optimal move rate on 4x4 Othello](figures/fig8_exact_4x4.png)

## Limitations

- Othello results are from 30 to 50 iterations on a CPU, with one training run for the
  main results and three seeds for the two comparisons. Differences smaller than the seed
  range should not be read as real.
- The opponents are simple. The strongest are a 4-ply positional heuristic and a plain
  MCTS player, so scores near 100% against the weaker ones say little about absolute
  strength.
- Boards larger than 6x6, longer training, other network sizes and a gated update rule
  (keeping a new network only if it beats the old one) have not been tried.
