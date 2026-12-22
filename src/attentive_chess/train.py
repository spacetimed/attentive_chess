import torch

from src.attentive_chess.model import Transformer, TransformerConfig
from src.attentive_chess.dataset import ChessData

from dataclasses import dataclass, asdict, field

from torch.utils.data import DataLoader

from uuid import uuid4

from time import perf_counter

@dataclass
class TrainConfig:
    run_tag: str = field(default_factory=lambda:uuid4().hex[:5])
    seed: int = 42
    batch_size: int = 128
    max_steps: int = 15_000
    log_interval: int = 50
    checkpoint_interval: int = 1000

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

    # load model/optimizer
    model_config = TransformerConfig()
    model = Transformer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # load datasets
    train_dataloader = DataLoader(
        ChessData('./data/action_value-00000-of-02148_data.bag'),
        batch_size=train_config.batch_size,
        shuffle=True
    )
    test_dataloader = DataLoader(
        ChessData('./data/action_value_data.bag'),
        batch_size=train_config.batch_size,
        shuffle=True
    )

    # print diagnostics
    print(f'[model]')
    print(f'  parameter count:', sum([p.numel() for p in model.parameters()]))
    [print(f'  {k}: {v}') for k,v in model_config.__dict__.items()]
    print(f'\n[datasets]')
    print(f'  loaded train data ({len(train_dataloader.dataset)} records)')
    print(f'  loaded test data  ({len(test_dataloader.dataset)} records)')
    print(f'\n[train]')
    [print(f'  {k}: {v}') for k,v in train_config.__dict__.items()]
    print(f'  device: {device}')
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

        if (step%train_config.log_interval==0) or (step==1):
            loss_val = loss.item()
            step_ps = (-last_step + (last_step:=step)) / (-last_time + (last_time:=perf_counter()))
            print(f'step {step:<6} loss {loss_val:.8f} | {step_ps:.2f} step/s')

        if (step%train_config.checkpoint_interval == 0):
            save_checkpoint(model, optimizer, step, train_config)

if __name__ == '__main__': 
    main()