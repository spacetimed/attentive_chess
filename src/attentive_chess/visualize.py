"""My goal here is to inject hooks into the model so we can poll stuff to visualize? Idk WIP"""

class VisualHook:
    """
        Visualizes and tracks state of:
            - Embeddings
            - Blocks
    """

    def __init__(self, model):
        self.embeddings = None
        self.blocks = {}

        model.blocks[0].register_forward_hook(self.capture_embeddings)

        for i, block in enumerate(model.blocks):
            block.register_forward_hook(self.capture_block(i))

    def capture_block(self, i):
        def hook(module, inputs, output):
            self.blocks[i] = output.detach()
        return hook

    def capture_embeddings(self, module, inputs, output):
        self.embeddings = inputs[0].detach()