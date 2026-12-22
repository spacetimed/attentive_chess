from pathlib import Path
import numpy as np

import torch
from torch.utils.data import Dataset

# hide apitools warning (google-apitools is deprecated and not needed)
import logging
logging.getLogger().addFilter(lambda record: not record.getMessage().startswith("apitools not found"))

from apache_beam import coders
from src.attentive_chess.utils import bagz

from src.attentive_chess.model import TransformerConfig as config
from src.attentive_chess.tokenizer import Tokenizer

class ChessData(Dataset):
    def __init__(self, shard_path) -> None:
        self.CODERS = {
            'fen':      coders.StrUtf8Coder(),
            'move':     coders.StrUtf8Coder(),
            'count':    coders.BigIntegerCoder(),
            'win_prob': coders.FloatCoder(),
        }
        self.CODERS['action_value'] = coders.TupleCoder((self.CODERS['fen'], self.CODERS['move'], self.CODERS['win_prob']))
        shard_path = Path.cwd()/shard_path
        self.reader = bagz.BagFileReader(str(shard_path))
        self.tokenizer = Tokenizer()
        self.edges = np.linspace(0.0, 1.0, config.num_bins + 1)[1:-1] # for bin idx calculation

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:

        fen, move, win_prob = self.CODERS['action_value'].decode(self.reader[idx])
        target_idx = np.searchsorted(self.edges, win_prob, side='left')
        inputs = self.tokenizer.encode(fen, move)

        X = torch.tensor(inputs, dtype=torch.long)  # [B, 79]
        Y = torch.tensor(target_idx, dtype=torch.long)  # [B]

        return X, Y

