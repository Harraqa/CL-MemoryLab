import torch
from torch.func import functional_call, grad, vmap
from torch.nn.functional import cross_entropy


class OnlineEWC:
    """One FP32 diagonal empirical Fisher and the last parameter vector."""

    def __init__(self, model, budget):
        self.fisher = {}
        self.anchor = {}
        self.required = 2 * sum(
            p.numel() * p.element_size() for p in model.parameters()
        )
        if self.required > budget:
            raise ValueError(f"EWC needs {self.required} bytes; budget is {budget}")

    def penalty(self, model):
        return sum(
            (self.fisher[k] * (p - self.anchor[k]).square()).sum()
            for k, p in model.named_parameters()
            if k in self.anchor
        )

    def update(self, model, x, y, learned, decay):
        model.eval()
        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())

        def example_loss(weights, image, target):
            out = functional_call(model, (weights, buffers), (image[None],))
            return cross_entropy(out[:, :learned], target[None])

        current = {k: torch.zeros_like(p) for k, p in params.items()}
        for images, labels in zip(x.split(4), y.split(4)):
            grads = vmap(grad(example_loss), in_dims=(None, 0, 0))(
                params, images, labels
            )
            for k, g in grads.items():
                current[k] += g.detach().square().sum(0) / len(x)
        self.fisher = {k: f + decay * self.fisher.get(k, 0) for k, f in current.items()}
        self.anchor = {k: p.detach().clone() for k, p in params.items()}
