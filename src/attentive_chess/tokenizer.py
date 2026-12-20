import chess

class Tokenizer:
    """encode a FEN string and move string into a structured 79-length input vector"""

    # from DeepMind/searchless_chess
    _CHARACTERS = [
        '0',
        '1',
        '2',
        '3',
        '4',
        '5',
        '6',
        '7',
        '8',
        '9',
        'a',
        'b',
        'c',
        'd',
        'e',
        'f',
        'g',
        'h',
        'p',
        'n',
        'r',
        'k',
        'q',
        'P',
        'B',
        'N',
        'R',
        'Q',
        'K',
        'w',
        '.',
    ]

    def __init__(self) -> None:
        self.char_map = {c: i for i,c in enumerate(self._CHARACTERS)}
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

        # add promotion variants, e.g. e7e8q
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

    def tokenize_fen(self, fen: str) -> list[int]:
        # [turn(1)] [board(64)] [castling(4)] [en passant(2)] [halfmove(3)] [fullmove(3)]

        # example:
        # 4r1k1/1p3pp1/p1p3rp/P1Qnq3/1PB5/4P3/5PPP/3R1RK1 b - - 5 27

        board, turn, castling, enpassant, halfmove, fullmove = fen.split(' ')
        out = [self.char_map.get(turn)]

        # prev = 0
        # print('size delta', -prev+(prev:=len(out)))

        # board (64)
        for rank in board.split('/'):
            for c in rank:
                if '0' <= c <= '9': 
                    out.extend([self.char_map.get('.')] * int(c))
                else: 
                    out.append(self.char_map.get(c))

        # castling (4)
        if castling == '-': castling = ''
        castling += '.' * (4-len(castling)) # pad by 4
        for c in castling: out.append(self.char_map.get(c))

        # en passant (2)
        if enpassant == '-': 
            out.extend([self.char_map.get('.')] * 2)
        else:
            for c in enpassant: out.append(self.char_map.get(c))

        # halfmove (3)
        halfmove += '.' * (3-len(halfmove))
        for c in halfmove: out.append(self.char_map.get(c))

        # fullmove (3)
        fullmove += '.' * (3-len(fullmove))
        for c in fullmove: out.append(self.char_map.get(c))

        assert len(out) == 77

        return out

    def tokenize(self, fen: str, move: str) -> list[int]:
        move_id: int = self.move_to_id[move]
        fen_ids: list[int] = self.tokenize_fen(fen)
        return [0] + fen_ids + [move_id]
