import argparse

from pathlib import Path

import torch

from tqdm import tqdm

from src.attentive_chess.model import Transformer, TransformerConfig
from src.attentive_chess.dataset import ChessData

from src.attentive_chess.train import TrainConfig

from torch.utils.data import DataLoader

def action_accuracy(data: ChessData, scores: list[float]) -> float:
    """Returns ratio of positions where model picks best Stockfish move."""
    best, chosen = {}, {}
    decode = data.CODERS['action_value'].decode
    for raw, score in zip(data.reader, scores, strict=True):
        fen, _, stockfish = decode(raw)
        best[fen] = max(best.get(fen, stockfish), stockfish)
        if fen not in chosen or score > chosen[fen][0]:
            chosen[fen] = (score, stockfish)
    return sum(chosen[fen][1] == best[fen] for fen in best) / len(best)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--from', dest='checkpoint', type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model_config = TransformerConfig(**checkpoint['model_config'])
    train_config = TrainConfig(**checkpoint['train_config'])

    model = Transformer(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])

    data = ChessData('data/action_value_data.bag')
    dataloader = DataLoader(data, batch_size=train_config.batch_size, shuffle=False)

    print(f'[model]')
    print(f'  parameter count:', sum([p.numel() for p in model.parameters()]))
    [print(f'  {k}: {v}') for k,v in model_config.__dict__.items()]
    print(f'\n[training]')
    print(f'  step: {checkpoint['step']}')
    print(f'\n[eval]')
    print(f'  device: {device}')
    print(f'  test data: {len(dataloader)} batches, {len(dataloader.dataset)} records')

    model.to(device)
    model.eval()
    loss_fn = torch.nn.NLLLoss(reduction='sum')
    total_loss = 0
    K = model_config.num_bins
    midpoints = (torch.arange(K, device=device) + 0.5) / K
    scores = []

    with torch.inference_mode():
        for X,Y in tqdm(dataloader): # B=128
            X,Y = X.to(device), Y.to(device) # [B,79], [B,]
            probs = model(X)[:,-1,:] # [B,128]
            total_loss += loss_fn(probs.log(), Y)
            scores.append(probs @ midpoints)

    test_loss = total_loss / len(dataloader.dataset)
    print(f'  test loss: {test_loss:.8f}')
    accuracy = action_accuracy(data, torch.cat(scores).tolist())
    print(f'  action accuracy: {accuracy:.2%}')

if __name__ == '__main__': 
    main()
