import torch

from dataclasses import dataclass, asdict

@dataclass
class Stage:
    dims: dict[str, int] # dimension name -> size
    col_labels: list[tuple[str, int, int]] # label contiguous rows [start, end)
    render: list[list[str]] # always 2D containing hex codes (color output)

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
        self.stages: dict[str, Stage|None] = {}
        self.stages['input tokens'] = None
        model.register_forward_hook(self.capture_io) # input/output/probs
        self.trace = lambda: {name: asdict(stage) for name, stage in self.stages.items() if stage}

    def input_stage(self, data):
        special_colors = {
            0:   ('bos', '#FF0000'),
            11:  ('empty', '#FF0000'),
            29:  ('white', '#FF0000'),
            30:  ('black', '#FF0000'),
        }

        inputs = inputs[0].detach()
        B,T = inputs.shape

        return Stage(
            dims={'B':B,'T':T},
            col_labels=[('BOS',0,1), ('FEN',1,78), ('MOVE',78,79)],
            render=render,
            special_colors=special_colors
        )

    def capture_io(self, module, inputs, output):
        self.stages['input tokens'] = input_stage(inputs[0].detach())
