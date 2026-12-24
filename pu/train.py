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


def weight_size(model):
    """Return the typical size of the weights of each layer, first layer first.

    The size is the root mean square: square all weights of the layer, take
    the mean, take the root. Large values mean the weights have grown.
    """
    return [p.pow(2).mean().sqrt().item() for p in model.parameters() if p.dim() >= 2]


def dead_units(model, x):
    """Return the share of dead units in each hidden layer, in percent.

    A unit is dead when its output is zero for every picture in `x`.
    A dead unit passes on no signal and gets no update, so it cannot learn.
    In a convolution layer one unit is one channel. It is dead when it is zero
    for every picture and at every position.
    """
    shares = []
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            if isinstance(layer, torch.nn.ReLU):
                # Put the unit axis last, then make one row per picture and position.
                flat = x.transpose(1, -1).reshape(-1, x.shape[1])
                shares.append((flat == 0).all(0).float().mean().item() * 100)
    return shares


def freeze(model, trainable):
    """Let only some weights of `model` change in later training.

    `trainable` has one tensor per parameter, in the order of model.parameters(),
    with 1 where a weight may change and 0 where it must stay. The gradient of a
    weight marked 0 is set to zero. Adam then leaves that weight exactly as it is,
    since this project uses no weight decay.
    """
    for p, mask in zip(model.parameters(), trainable, strict=True):
        p.register_hook(lambda grad, mask=mask: grad * mask)


def variety(model, x):
    """Return how varied the responses of each hidden layer are: the effective rank.

    Each row of a layer's response table is one picture (in a convolution layer,
    one picture at one position), each column is one unit. If all units respond
    alike, the table carries few independent signals and the effective rank is
    near 1. If every unit carries its own signal, it is near the number of units.
    Dead units add nothing to it. Effective rank (Roy and Vetterli, 2007): take the
    singular values of the table, divide them by their sum, and return e to the
    power of their entropy.
    """
    ranks = []
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            if isinstance(layer, torch.nn.ReLU):
                flat = x.transpose(1, -1).reshape(-1, x.shape[1]).double()
                # Singular values from the small units-by-units table, so a long table is cheap.
                s = torch.linalg.eigvalsh(flat.T @ flat).clamp(min=0).sqrt()
                ranks.append(torch.special.entr(s / s.sum()).sum().exp().item())
    return ranks


def probe(model, x, labels, x_val, labels_val, epochs, batch, lr, g, trainable=None,
          every_epoch=False):
    """Measure plasticity: how well can `model` learn a new task?

    We train a copy with a fresh Adam and return the copy's accuracy.
    The copy is thrown away, so `model` itself is never changed.
    With `trainable`, only the marked weights of the copy may change. See `freeze`.
    With `every_epoch`, return the accuracy after each epoch: a learning curve.
    """
    trial = copy.deepcopy(model)
    if trainable is not None:
        freeze(trial, trainable)
    opt = torch.optim.Adam(trial.parameters(), lr=lr)
    scores = []
    # One epoch at a time draws the same batch orders from `g` as all epochs at once.
    for _ in range(epochs):
        train(trial, opt, x, labels, 1, batch, g)
        scores.append(accuracy(trial, x_val, labels_val))
    return scores if every_epoch else scores[-1]
