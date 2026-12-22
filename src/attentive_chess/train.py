import csv
from pathlib import Path

import torch

from src.attentive_chess.model import Transformer, TransformerConfig
from src.attentive_chess.dataset import ChessData

from dataclasses import dataclass, asdict, field

from torch.utils.data import ConcatDataset, DataLoader, Subset

from uuid import uuid4

from time import perf_counter

@dataclass
class TrainConfig:
    run_tag: str = field(default_factory=lambda:uuid4().hex[:5])
    seed: int = 42
    batch_size: int = 128
    val_size: int = 2048
    max_steps: int = 250_000
    log_interval: int = 250
    checkpoint_interval: int = 5_000
    learning_rate: float = 1e-4

def save_checkpoint(model, optimizer, step, train_config):
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'model_config': asdict(model.config),
        'train_config': asdict(train_config),
    }, f'checkpoints/{train_config.run_tag}_step_{step}.pt')

def main():
    torch.manual_seed(42)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    train_config = TrainConfig()
    log_path = Path('logs') / f'{train_config.run_tag}.csv'
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open('x', newline='') as f:
        csv.writer(f).writerow(['step', 'train_loss', 'val_loss', 'steps_per_sec'])

    # load model/optimizer
    model_config = TransformerConfig()
    model = Transformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate)

    # load datasets
    paths = sorted(Path('data').glob('action_value-?????-of-02148_data.bag'))
    if not paths:
        raise FileNotFoundError('No action-value training shards found in data/')
    shards = [ChessData(path) for path in paths]
    first = shards[0]
    split = len(first) - train_config.val_size
    val_data = Subset(first, range(split, len(first)))
    train_data = ConcatDataset([Subset(first, range(split)), *shards[1:]])
    train_dataloader = DataLoader(
        train_data,
        batch_size=train_config.batch_size,
        shuffle=True
    )
    val_dataloader = DataLoader(val_data, batch_size=train_config.batch_size)
    val_batches = [(x.to(device), y.to(device)) for x, y in val_dataloader]

    # print diagnostics
    print(f'[model]')
    print(f'  parameter count:', sum([p.numel() for p in model.parameters()]))
    [print(f'  {k}: {v}') for k,v in model_config.__dict__.items()]
    print(f'\n[datasets]')
    print(f'  loaded train data ({len(train_data)} records, {len(shards)} shards)')
    print(f'  loaded val data   ({len(val_data)} records)')
    print(f'\n[train]')
    [print(f'  {k}: {v}') for k,v in train_config.__dict__.items()]
    print(f'  device: {device}')
    print(f'  log: {log_path}')
    print()

    model.train()
    loss_fn = torch.nn.NLLLoss() # can swap to CrossEntropy, need to modify model.py to return logits instead of softmax

    # metrics
    last_time = perf_counter()
    last_step = 0

    train_iter = iter(train_dataloader)
    for step in range(1,train_config.max_steps+1):
        try:
            X,Y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dataloader) # new shuffled dataset
            X,Y = next(train_iter)

        X,Y = X.to(device), Y.to(device)
        
        optimizer.zero_grad()
        move_probs = model(X)[:,-1,:] # [B, 128]
        loss = loss_fn(move_probs.log(), Y)

        loss.backward()
        optimizer.step()

        if step == 1 or step % train_config.log_interval == 0 or step == train_config.max_steps:
            train_loss = loss.item()
            step_ps = (-last_step + (last_step:=step)) / (-last_time + (last_time:=perf_counter()))
            model.eval()
            with torch.inference_mode():
                val_sum = torch.zeros((), device=device)
                for x, y in val_batches:
                    val_sum += loss_fn(model(x)[:, -1, :].log(), y) * len(y)
                val_loss = val_sum.item() / len(val_data)
            model.train()
            with log_path.open('a', newline='') as f:
                csv.writer(f).writerow([step, train_loss, val_loss, step_ps])
            print(f'step {step:<6} loss {train_loss:.8f} | val {val_loss:.8f} | {step_ps:.2f} step/s')

        if (step%train_config.checkpoint_interval == 0):
            save_checkpoint(model, optimizer, step, train_config)

if __name__ == '__main__': 
    main()
