import chess

class Tokenizer:
    """encode a FEN string and move string into a structured 79-length input vector"""

    def __init__(self) -> None:
        print('hi')
        self.move_to_id = {}
        self.id_to_move = {}

        self._build_move_ids()

    def _build_move_ids(self) -> None:
        # borrowed this idea from DeepMind's utils.py, but implemented it a bit differently

        board = chess.BaseBoard.empty()
        self.moves = [] # ≤1968 

        # all legal moves (from square s) are a subset of {knight U queen}
        # iterate through all 64 squares, get all legal moves
        for s in range(64):
            valid_dests = [] # no set() because want deterministic ids
            queen, knight = chess.Piece.from_symbol('Q'), chess.Piece.from_symbol('N')
            s_str = chess.square_name(s)

            board.set_piece_at(s, queen)
            for a in board.attacks(s): valid_dests.append(chess.square_name(a))

            board.set_piece_at(s, knight)
            for a in board.attacks(s): valid_dests.append(chess.square_name(a))

            board.remove_piece_at(s)

            for d in valid_dests: self.moves.append(s_str + d)

        # also add promotion variants