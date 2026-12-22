import torch


def dark_loss(logits, teacher, widths):
    mask = (
        torch.arange(logits.shape[1], device=logits.device)[None, :] < widths[:, None]
    )
    return (((logits - teacher).square() * mask).sum(1) / widths).mean()
