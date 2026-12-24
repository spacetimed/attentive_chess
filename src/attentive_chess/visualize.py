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
        #self.trace['input'] = {'data': None, 'dims': ['B','T'], ''

        #self.trace['input']['data'] = None  # [B,T] 
        # self.trace['input']'] = {'dims': ['B','T'], }

        self.trace['input tokens'] = None

        # self.trace['embed'] = None  # [B,T,C] 
        # self.trace['blocks'] = {}   # i -> [B,T,C]
        # self.trace['logits'] = None # [B,T,K]
        # self.trace['probs'] = None  # [B,K]
        # self.trace['scores'] = None # [B]

        model.register_forward_hook(self.capture_io) # input/output/probs
        #model.bin_head.register_forward_hook(self.capture_logits) # logits
        #for i, block in enumerate(model.blocks):
        #    if i == 0: block.register_forward_hook(self.capture_embeddings) # embed
        #    block.register_forward_hook(self.capture_block(i)) # blocks

    def flatten(self, tensor: torch.Tensor) -> list[list[str]]:
        """Return a 2D grid of #RRGGBB colors, folding trailing dimensions into RGB."""
        if tensor is None: return []
        x = tensor.detach().float()
        if x.ndim < 2: x = x.reshape(-1, 1)

        if x.ndim == 2:
            if not x.numel(): return x.tolist()
            lo, hi = x.min().clamp_max(0), x.max().clamp_min(0)
            heat = ((x - lo) / (hi - lo).clamp_min(1e-8)).sqrt()
            rgb = heat[..., None] * x.new_tensor([255, 85, 85])
        else:
            features = x.flatten(2)
            if features.size(-1) < 3:
                features = torch.nn.functional.pad(features, (0, 3 - features.size(-1)))
            channels = [part.mean(-1) for part in features.tensor_split(3, dim=-1)]
            rgb = torch.stack(channels, dim=-1).sigmoid() * 255

        return [[f'#{r:02x}{g:02x}{b:02x}' for r, g, b in row] for row in rgb.round().byte().tolist()]

    def serialize(self):
        """convert all tensors in trace to 2D lists"""
        return {k: self.flatten(v) for k,v in self.trace.items()}

    def capture_io(self, module, inputs, output):
        self.trace['input tokens'] = inputs[0].detach()
        # self.trace['output'] = output[:, -1, :].detach()

    # def capture_logits(self, module, inputs, output):
    #     self.trace['logits'] = output.detach()

    # def capture_block(self, i):
    #     def hook(module, inputs, output): self.trace['blocks'][i] = output.detach()
    #     return hook

    # def capture_embeddings(self, module, inputs, output):
    #     self.trace['embed'] = inputs[0].detach()
