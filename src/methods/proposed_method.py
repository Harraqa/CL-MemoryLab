from .der import dark_loss
from .replay import replay_loss


def hybrid_loss(logits, labels, learned, teacher, widths, alpha):
    return replay_loss(logits, labels, learned) + alpha * dark_loss(
        logits, teacher, widths
    )
