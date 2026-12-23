from pathlib import Path

import argparse
import chess
import torch

from src.attentive_chess.tokenizer import Tokenizer
from src.attentive_chess.model import Transformer, TransformerConfig

from src.attentive_chess.train import TrainConfig

class ChessEngine:
    """Loads a checkpoint from trained model and provides the capability to play moves."""

    def __init__(self, checkpoint_path: Path, temperature: float = 0.0) -> None:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

        model_config = TransformerConfig(**checkpoint['model_config'])
        train_config = TrainConfig(**checkpoint['train_config'])

        self.model = Transformer(model_config)
        self.model.load_state_dict(checkpoint['model_state_dict'])

        self.tokenizer = Tokenizer()

        K = self.model.config.num_bins
        self.midpoints = (torch.arange(K, device=self.device) + 0.5) / K

        # prepare for inference
        self.model.to(self.device)
        self.model.eval()

        self.temperature = temperature

        num_params = sum([p.numel() for p in self.model.parameters()])

        self.info_dict = dict()
        wrapped_model_dict = {'parameter_count': num_params}
        wrapped_model_dict.update(model_config.__dict__)
        self.info_dict['model'] = wrapped_model_dict 
        self.info_dict['train'] = train_config.__dict__
        self.info_dict['misc'] = {'device': str(self.device), 'temperature': self.temperature}

        print(f'[model]')
        print(f'  parameter count:', sum([p.numel() for p in self.model.parameters()]))
        [print(f'  {k}: {v}') for k,v in model_config.__dict__.items()]
        print(f'\n[inference]')
        print(f'  step: {checkpoint['step']}')
        print(f'  device: {self.device}\n')

    

    def analyze(self, board: chess.Board) -> dict[chess.Move, float]:
        """Returns expected probability for all legal moves on given board."""

        moves = list(board.legal_moves)
        if not moves: return {}
        fen = board.fen()

        inputs = [self.tokenizer.encode(fen, m.uci()) for m in moves]
        X = torch.tensor(inputs, dtype=torch.long, device=self.device)

        # for each probability bin, calc expected value (∑ bin_i * P_i[x] )
        with torch.inference_mode(): probs = self.model(X)[:,-1,:]
        scores = probs @ self.midpoints
        
        return dict(zip(moves, scores.tolist()))

    def play(self, board: chess.Board) -> chess.Move:
        """Choose the best move from a board using analyze(board) randomly sampled with temperature (if temperature=0.0, sample max greedily; games will be deterministic)."""

        scores: dict[chess.Move, float] = self.analyze(board)
        if self.temperature == 0.0: return max(scores, key=scores.__getitem__)

        moves = list(scores.keys())
        probs = torch.tensor(list(scores.values()))
        distribution = torch.nn.functional.softmax(probs/self.temperature, dim=-1)
        move_idx = int(torch.multinomial(distribution, num_samples=1).item())

        return moves[move_idx]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--from', dest='checkpoint', type=Path, required=True)
    args = parser.parse_args()
    engine = ChessEngine(args.checkpoint)

    board = chess.Board()
    scores = engine.analyze(board)
    for move, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        print(f'{move.uci()}  {score:.4f}')

if __name__ == '__main__':
    main()