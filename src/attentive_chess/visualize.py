"""My goal here is to inject hooks into the model so we can poll stuff to visualize? Idk WIP"""

class VisualHook:
    def __init__(self, model):
        self.embeddings = None
        model.blocks[0].register_forward_hook(self.capture_embeddings)

    def capture_embeddings(self, module, inputs, output):
        self.embeddings = inputs[0].detach()