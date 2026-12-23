"""Allows you to launch a checkpoint with --from and play against it in your browser."""

import argparse
import chess
import chess.svg

from flask import Flask, render_template, request

from pathlib import Path

from src.attentive_chess.engine import ChessEngine

app = Flask(__name__)
board = chess.Board()

parser = argparse.ArgumentParser()
parser.add_argument('--from', dest='checkpoint', type=Path, required=True)
args = parser.parse_args()

engine = ChessEngine(args.checkpoint)

@app.get('/')
def index():
    svg = chess.svg.board(board, size=600)
    return render_template('index.html', board=svg)

@app.post('/move')
def move():
    uci = request.json['move']

    try:
        board.push_uci(uci)
    except ValueError:
        return 'Illegal move', 400

    # bot move
    if not board.is_game_over(): board.push(engine.play(board, temperature=0.02))

    return chess.svg.board(board, size=600)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000)
