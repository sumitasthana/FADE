import torch
from torch import nn

# Tier S model from the plan: 784-256-256-256-10, ReLU, no normalization layers.
SIZES = [784, 256, 256, 256, 10]


def init_linear(layer, g):
    """Give one layer fresh random weights drawn from generator `g`.

    Same range as PyTorch's default for nn.Linear: plus or minus 1/sqrt(inputs).
    Values are drawn on the CPU and copied, so this also works on a GPU layer.
    It also works for a convolution layer. There, "inputs" is the number of
    values one output unit reads: input channels times kernel height times width.
    """
    bound = layer.weight[0].numel() ** -0.5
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


def make_cnn(g):
    """Return a new small CNN for 32 by 32 colour images, weights drawn from `g`.

    This is the tier M model. A CNN is a network built from convolution layers,
    which look at small patches of the picture. No normalization layers, as in tier S.
    Two convolution layers, each followed by ReLU and a pooling step that halves
    the picture size (32 to 16 to 8). Then two fully connected layers.
    The last layer is an nn.Linear, so a "new last layer" works as in tier S.
    """
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 8 * 8, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )
    for layer in model:
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            init_linear(layer, g)
    return model
