from .finetuning import supervised


def replay_loss(logits, labels, learned):
    return supervised(logits, labels, learned)
