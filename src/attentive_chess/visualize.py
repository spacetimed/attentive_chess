import torch

from dataclasses import dataclass, asdict

from .tokenizer import Tokenizer

@dataclass
class Stage:
    dims: dict[str, int] # dimension name -> size
    col_labels: list[tuple[str, int, int]] # label contiguous cols [start, end)
    render: list[list[str]] # 2D matrix of colors
    legend: dict[str, str] # label -> color
    row_labels: list[str] | None = None
    values: list[list[int]] | None = None

class VisualHook:
    """
    Visualizes and tracks state of (all C/K dims are converted to RGB):
        - Tokenized input: [B,T]
        - Embeddings: [B,T,C]
        - Each block: [B,T,C]
        - Logits: [B,T,K]
        - Probabilities: [B,K] (last T idx for each B)
        - Output Scores: [B] (pure probability score)
    """

    def __init__(self, model, tokenizer=None):
        self.tokenizer = tokenizer or Tokenizer()
        self.stages: dict[str, Stage|None] = {}
        self.stages['input tokens'] = None
        model.register_forward_hook(self.capture_io) # input/output/probs
        self.trace = lambda: {name: asdict(stage) for name, stage in self.stages.items() if stage}

    def input_stage(self, data: torch.Tensor) -> Stage:
        B, T = data.shape
        legend = {
            'bos': '#BCBCC4', 'white': '#9ED5FF', 'black': '#FF907E',
            'empty': '#48576B', 'metadata': '#B799EB', 'move': '#FFCB65',
        }
        chars = {i: c for c, i in self.tokenizer.char_map.items()}

        def color(col, token):
            if col == 0: return legend['bos']
            if col == T - 1: return legend['move']
            if not 2 <= col < 66: return legend['metadata']
            piece = chars[token]
            if piece == '.': return legend['empty']
            return legend['white' if piece.isupper() else 'black']

        rows = data.tolist()
        return Stage(
            dims={'B': B, 'T': T},
            col_labels=[('BOS', 0, 1), ('FEN', 1, T-1), ('MOVE', T-1, T)],
            render=[[color(i, token) for i, token in enumerate(row)] for row in rows],
            legend=legend,
            row_labels=[self.tokenizer.id_to_move[row[-1]] for row in rows],
            values=rows,
        )

    def capture_io(self, module, inputs, output):
        self.stages['input tokens'] = self.input_stage(inputs[0].detach())
