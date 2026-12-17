import copy

import torch
import torch.nn.functional as F


def train(model, opt, x, labels, epochs, batch, g):
    """Train `model` in place. Generator `g` fixes the batch order."""
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=g).to(x.device)
        for i in range(0, len(x), batch):
            idx = order[i : i + batch]
            loss = F.cross_entropy(model(x[idx]), labels[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()


def accuracy(model, x, labels):
    """Return accuracy in points (0 to 100) over all ten outputs."""
    with torch.no_grad():
        return (model(x).argmax(1) == labels).float().mean().item() * 100


def probe(model, x, labels, x_val, labels_val, epochs, batch, lr, g):
    """Measure plasticity: how well can `model` learn a new task?

    We train a copy with a fresh Adam and return the copy's accuracy.
    The copy is thrown away, so `model` itself is never changed.
    """
    trial = copy.deepcopy(model)
    opt = torch.optim.Adam(trial.parameters(), lr=lr)
    train(trial, opt, x, labels, epochs, batch, g)
    return accuracy(trial, x_val, labels_val)
