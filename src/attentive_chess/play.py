"""Allows you to launch a checkpoint with --from and play against it in your browser."""

import argparse
import chess
import chess.svg

from flask import Flask, render_template, request, redirect

from pathlib import Path
from time import monotonic

from src.attentive_chess.engine import ChessEngine
from src.attentive_chess.visualize import VisualHook

import yaml


app = Flask(__name__)
board = chess.Board()
started_at = finished_at = None
last_trace = None

parser = argparse.ArgumentParser()
parser.add_argument('--from', dest='checkpoint', type=Path, required=True)
args = parser.parse_args()

engine = ChessEngine(args.checkpoint, temperature=0.005)
visual = VisualHook(engine.model)

info = yaml.safe_dump(engine.info_dict, sort_keys=False)

print(info)

def game_state():
    values = (0, 1, 3, 3, 5, 9, 0)  # indexed by chess piece type
    material = sum(values[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())

    outcome = board.outcome()
    if outcome is None:
        status = 'check' if board.is_check() else ''
    elif outcome.winner is None:
        status = f"draw ({outcome.termination.name.lower().replace('_', ' ')})"
    else:
        status = 'checkmate — you win' if outcome.winner == chess.WHITE else 'checkmate — you lose'

    svg = chess.svg.board(board, size=600,
        lastmove=board.peek() if board.move_stack else None,
        check=board.king(board.turn) if board.is_check() else None)
    elapsed = (finished_at or monotonic()) - started_at if started_at is not None else None
    return dict(board=svg, status=status, material=f'{material:+d}' if material else '0',
                game_over=bool(outcome), elapsed=elapsed, trace=last_trace)

@app.get('/')
def index():
    return render_template('index.html', info=info, **game_state())

@app.post('/restart')
def restart():
    global started_at, finished_at, last_trace
    board.reset()
    started_at = finished_at = None
    last_trace = None
    return redirect('/')

@app.post('/move')
def move():
    global started_at, finished_at, last_trace
    uci = request.json['move']
    if board.is_game_over() or board.turn != chess.WHITE or uci == '0000':
        return 'Illegal move', 400

    try:
        board.push_uci(uci)
    except ValueError:
        if any(m.promotion and m.uci()[:4] == uci for m in board.legal_moves):
            return 'Promotion required', 409
        return 'Illegal move', 400

    if started_at is None:
        started_at = monotonic()

    # engine move
    last_trace = None
    if not board.is_game_over():
        reply = engine.play(board)
        idx = list(board.legal_moves).index(reply)
        last_trace = visual.trace(idx)
        board.push(reply)
    if board.is_game_over(): finished_at = monotonic()

    return game_state()

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=True)
