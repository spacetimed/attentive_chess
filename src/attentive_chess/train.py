import torch

from src.attentive_chess.model import Transformer, TransformerConfig
from src.attentive_chess.dataset import ChessData

from dataclasses import dataclass, asdict

from torch.utils.data import DataLoader

@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 4
    max_steps: int = 1000
    log_interval: int = 50

def main():
    torch.manual_seed(42)
    train_config = TrainConfig()

    # load model/optimizer
    model_config = TransformerConfig()
    model = Transformer(model_config)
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
    print(f'  loaded train data ({len(train_dataloader)} records)')
    print(f'  loaded test data  ({len(test_dataloader)} records)')
    print(f'\n[train]')
    [print(f'  {k}: {v}') for k,v in train_config.__dict__.items()]
    print()

    model.train()
    loss_fn = torch.nn.NLLLoss() # can swap to CrossEntropy, need to modify model.py to return logits instead of softmax

    train_iter = iter(train_dataloader)
    X,Y = next(train_iter)
    for step in range(1,train_config.max_steps+1):
        #try:
        #    X,Y = next(train_iter)
        #except StopIteration:
        #    train_iter = iter(train_dataloader) # new shuffled dataset
        #    X,Y = next(train_iter)
        
        optimizer.zero_grad()
        move_probs = model(X)[:,-1,:] # [B, 128]
        loss = loss_fn(move_probs.log(), Y)

        if (step%train_config.log_interval==0) or (step==1) or (step==train_config.max_steps-1):
            print(f'step {step:<6}{loss.item():.8f}  loss')

        loss.backward()
        optimizer.step()

if __name__ == '__main__': main()