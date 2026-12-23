"""My goal here is to inject hooks into the model so we can poll stuff to visualize? Idk WIP"""

class VisualHook:
    """
        Visualizes and tracks state of:
            - Input tokens
            - Embeddings
            - Blocks
            - Output probabilities
    """

    def __init__(self, model):
        self.tokens = None
        self.embeddings = None
        self.blocks = {}
        self.output = None

        model.register_forward_hook(self.capture_io)
        model.blocks[0].register_forward_hook(self.capture_embeddings)

        for i, block in enumerate(model.blocks):
            block.register_forward_hook(self.capture_block(i))

    def trace(self, idx: int = 0) -> dict:
        return {
            'tokens': [self.tokens[idx].tolist()],
            'embeddings': self.embeddings[idx].tolist(),
            'blocks': [block[idx].tolist() for block in self.blocks.values()],
            'output': [self.output[idx].tolist()],
        }

    def capture_io(self, module, inputs, output):
        self.tokens = inputs[0].detach()
        self.output = output[:, -1, :].detach()

    def capture_block(self, i):
        def hook(module, inputs, output):
            self.blocks[i] = output.detach()
        return hook

    def capture_embeddings(self, module, inputs, output):
        self.embeddings = inputs[0].detach()
