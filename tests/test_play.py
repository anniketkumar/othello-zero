import sys

import play
from net import Net
import torch
from games import TicTacToe


def test_full_game_against_network(tmp_path, monkeypatch, capsys):
    game = TicTacToe()
    torch.save({"net": Net(game).state_dict()}, tmp_path / "c.pt")
    moves = iter(f"{c}{r}" for r in "123" for c in "abc")  # may be illegal; play retries
    monkeypatch.setattr("builtins.input", lambda _: next(moves))
    monkeypatch.setattr(sys, "argv", ["play.py", "--game", "tictactoe", "--sims", "5",
                                      "--checkpoint", str(tmp_path / "c.pt")])
    play.main()
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1] in ("you win", "the network wins", "draw")
