# othello-zero

Self-play reinforcement learning for Othello and tic-tac-toe, in the style of AlphaZero.
A small convolutional network is trained from scratch, with no human games, on the
positions produced by Monte Carlo tree search playing against itself. Everything runs
on a CPU with PyTorch and NumPy.

## Setup

```
pip install -r requirements.txt
python -m pytest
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

## Results

Settings: 6x6 Othello, 50 iterations of 100 self-play games, 50 simulations per move,
seed 0. Matches use 100 games per opponent, half as each colour, 50 simulations, no
noise and the most visited move.

| Opponent | Wins | Draws | Losses |
|---|---|---|---|
| random | 100 | 0 | 0 |
| greedy | 100 | 0 | 0 |
| heuristic | 100 | 0 | 0 |

The heuristic is a 2-ply alpha-beta search on corner, edge and mobility scores. The
tic-tac-toe network draws every game against minimax and never loses to random.

Without noise both sides play almost deterministically, so the 100 games contain many
repeats and these scores are less conclusive than they look. Everything is from a
single seed.

![Learning curve](figures/fig1_learning_curve.png)

Search matters less than expected against this opponent: the final network's raw policy
(no search) wins 90 of 100, and 10 simulations already win all 100.

![Search ablation](figures/fig2_search_ablation.png)

The second player's win rate in self-play hovers around 50% (0.54 at the end).

![Second player win rate](figures/fig3_white_win_rate.png)
