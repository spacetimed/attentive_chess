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
        # token ids are a bit different (due to loop ordering and design differences)

        board = chess.BaseBoard.empty()
        self.moves = [] # ≤1968, contains all str moves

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

        # add promotion variants, e.g. e7e8q (requires additional information)
        promo_pieces = ['q', 'r', 'b', 'n']
        for rank_start, rank_end in [(2,1), (7,8)]:
            for file_ord in range(ord('a'), ord('h')+1):
                for piece in promo_pieces:
                    file = chr(file_ord)
                    self.moves.append(f'{file}{rank_start}{file}{rank_end}{piece}')

                    # left diagonal promotions (exclude file a)
                    if file_ord > ord('a'):
                        file_left = chr(file_ord-1)
                        self.moves.append(f'{file}{rank_start}{file_left}{rank_end}{piece}')

                    # right diagonal promotions (exclude file h)
                    if file_ord < ord('h'):
                        file_right = chr(file_ord+1)
                        self.moves.append(f'{file}{rank_start}{file_right}{rank_end}{piece}')

        assert len(self.moves) == 1968

        for i,m in enumerate(self.moves):
            self.move_to_id[m] = i
            self.id_to_move[i] = m