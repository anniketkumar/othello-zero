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
