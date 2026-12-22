from torch.nn.functional import cross_entropy


def supervised(logits, labels, learned):
    return cross_entropy(logits[:, :learned], labels)
