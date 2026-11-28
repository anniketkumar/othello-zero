"""Play against a trained network in the terminal.

    python play.py --game othello --size 6 --checkpoint results/othello6_s0/checkpoint.pt

Moves are a column letter and row number, such as d3. You are X and move first;
use --second to move second.
"""
import argparse

import torch

from mcts import mcts_player
from net import Net, policy_value
from train import make_game


def show(game, s, first_to_move):
    """Print the board with X for the first player and O for the second."""
    s = s if first_to_move else -s
    chars = {1: "X", -1: "O", 0: "."}
    print("  " + " ".join("abcdefghijklmnopqrstuvwxyz"[:game.size]))
    for i, row in enumerate(s):
        print(f"{i + 1:<2}" + " ".join(chars[v] for v in row))


def ask_move(game, s):
    """Read a legal move from the player."""
    legal = game.legal_actions(s)
    n = game.size
    while True:
        text = input("your move: ").strip().lower()
        if len(text) >= 2 and text[0].isalpha() and text[1:].isdigit():
            col, row = ord(text[0]) - ord("a"), int(text[1:]) - 1
            if 0 <= col < n and 0 <= row < n and row * n + col in legal:
                return row * n + col
        print("not a legal move")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", choices=["tictactoe", "othello"], required=True)
    p.add_argument("--size", type=int, default=6)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sims", type=int, default=200, help="search effort of the network")
    p.add_argument("--second", action="store_true", help="let the network move first")
    args = p.parse_args()

    game = make_game(args.game, args.size)
    net = Net(game)
    net.load_state_dict(torch.load(args.checkpoint)["net"])
    ai = mcts_player(game, policy_value(game, net), sims=args.sims)

    s, first_to_move = game.initial_state(), True
    human_turn = not args.second
    while not game.is_terminal(s):
        print()
        show(game, s, first_to_move)
        if game.legal_actions(s) == [getattr(game, "pass_action", None)]:
            print("you pass" if human_turn else "the network passes")
            a = game.pass_action
        elif human_turn:
            a = ask_move(game, s)
        else:
            a = ai(s)
            print(f"network plays {'abcdefghijklmnopqrstuvwxyz'[a % game.size]}{a // game.size + 1}")
        s = game.next_state(s, a)
        first_to_move, human_turn = not first_to_move, not human_turn

    print()
    show(game, s, first_to_move)
    # the result is for the player who would move next
    outcome = game.result(s) * (1 if human_turn else -1)
    print("you win" if outcome > 0 else "the network wins" if outcome < 0 else "draw")


if __name__ == "__main__":
    main()
