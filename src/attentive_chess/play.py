"""Allows you to launch a checkpoint with --from and play against it in your browser."""

import argparse
import chess
import chess.svg

from flask import Flask, render_template, request

from pathlib import Path

from src.attentive_chess.engine import ChessEngine

import yaml


app = Flask(__name__)
#board = chess.Board()
board = chess.Board('8/5P1P/8/8/5k2/8/8/6K1 w - - 0 1')

parser = argparse.ArgumentParser()
parser.add_argument('--from', dest='checkpoint', type=Path, required=True)
args = parser.parse_args()

engine = ChessEngine(args.checkpoint)

info = yaml.safe_dump(engine.info_dict, sort_keys=False)

print(info)

@app.get('/')
def index():
    svg = chess.svg.board(board, size=600)
    return render_template('index.html', board=svg, info=info)

@app.post('/move')
def move():
    uci = request.json['move']

    try:
        board.push_uci(uci)
    except ValueError:
        if any(m.promotion and m.uci()[:4] == uci for m in board.legal_moves):
            return 'Promotion required', 409
        return 'Illegal move', 400

    # bot move
    if not board.is_game_over(): board.push(engine.play(board, temperature=0.005))

    return chess.svg.board(board, size=600)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=True)
