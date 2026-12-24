import torch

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

    def __init__(self, model):
        self.trace = {}

        # trace always contains 2D matrices -- any 3rd dimension (e.g. C/K) is flattened into an (r,g,b) for easier 2D visualization!
        self.trace['input'] = None  # [B,T] 
        self.trace['embed'] = None  # [B,T,C] 
        self.trace['blocks'] = {}   # i -> [B,T,C]
        self.trace['logits'] = None # [B,T,K]
        self.trace['probs'] = None  # [B,K]
        self.trace['scores'] = None # [B]

        model.register_forward_hook(self.capture_io) # input/output/probs
        model.bin_head.register_forward_hook(self.capture_logits) # logits
        for i, block in enumerate(model.blocks):
            if i == 0: block.register_forward_hook(self.capture_embeddings) # embed
            block.register_forward_hook(self.capture_block(i)) # blocks

    def flatten(self, tensor):
        """Return a 2D grid of scalars or RGB pixels, one grid per block."""
        if tensor is None: return None
        if isinstance(tensor, dict): return [self.flatten(block) for block in tensor.values()]
        if tensor.ndim == 1: tensor = tensor[:, None]
        elif tensor.ndim == 3:
            # might change this, an rgb algo
            channels = [part.mean(-1) for part in tensor.tensor_split(3, dim=-1)]
            rgb = torch.stack(channels, dim=-1)
            tensor = (rgb.sigmoid() * 255).round().byte()
        return tensor.tolist()

    def serialize(self):
        """convert all tensors in trace to 2D lists"""
        return {k: self.flatten(v) for k,v in self.trace.items()}

    def capture_logits(self, module, inputs, output):
        self.trace['logits'] = output.detach()

    def capture_io(self, module, inputs, output):
        self.trace['input'] = inputs[0].detach()
        self.trace['output'] = output[:, -1, :].detach()

    def capture_block(self, i):
        def hook(module, inputs, output): self.trace['blocks'][i] = output.detach()
        return hook

    def capture_embeddings(self, module, inputs, output):
        self.trace['embed'] = inputs[0].detach()
