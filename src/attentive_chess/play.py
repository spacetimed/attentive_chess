"""Allows you to launch a checkpoint with --from and play against it in your browser."""

import chess
import chess.svg

from flask import Flask, render_template

app = Flask(__name__)
board = chess.Board()

@app.get('/')
def index():
    svg = chess.svg.board(board, size=600)
    return render_template('index.html', board=svg)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000)
