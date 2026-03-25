def accuracy(preds, labels):
    """
    preds: model output logits, shape = [batch_size, num_classes]
    labels: true labels, shape = [batch_size]
    """
    return (preds.argmax(dim=1) == labels).float().mean()