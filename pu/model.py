import torch
from torch import nn

# Tier S model from the plan: 784-256-256-256-10, ReLU, no normalization layers.
SIZES = [784, 256, 256, 256, 10]


def init_linear(layer, g):
    """Give one layer fresh random weights drawn from generator `g`.

    Same range as PyTorch's default for nn.Linear: plus or minus 1/sqrt(inputs).
    Values are drawn on the CPU and copied, so this also works on a GPU layer.
    """
    bound = layer.in_features**-0.5
    with torch.no_grad():
        for p in (layer.weight, layer.bias):
            p.copy_(torch.empty(p.shape).uniform_(-bound, bound, generator=g))


def make_mlp(g):
    """Return a new network with weights drawn from generator `g`."""
    layers = []
    for n_in, n_out in zip(SIZES, SIZES[1:]):
        linear = nn.Linear(n_in, n_out)
        init_linear(linear, g)
        layers += [linear, nn.ReLU()]
    return nn.Sequential(*layers[:-1])  # no ReLU after the output layer
