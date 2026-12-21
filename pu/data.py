import torch

from pu.rng import gen


def load_fashion_mnist(root="data"):
    """Return all 60,000 training images as flat vectors in [0, 1], and their classes.

    Only the training file is read here. The official test set is read only
    by the final evaluation script.
    """
    import torchvision

    ds = torchvision.datasets.FashionMNIST(root, train=True, download=True)
    return ds.data.float().div(255).flatten(1), ds.targets


def load_cifar10(root="data"):
    """Return all 50,000 CIFAR-10 training images and their classes.

    Each image has the shape (3, 32, 32): 3 colours, 32 by 32 pixels, values in [0, 1].
    Only the training file is read here, as for FashionMNIST.
    """
    import torchvision

    ds = torchvision.datasets.CIFAR10(root, train=True, download=True)
    # The file stores (height, width, colour). PyTorch wants the colour first.
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
    return x, torch.tensor(ds.targets)


def split(x, y, seed, train_per_class, val_per_class):
    """Pick a class-balanced training subset and a separate validation split.

    The two never share an image. The choice depends only on the seed.
    """
    g = gen(seed, "data")
    train_idx, val_idx = [], []
    for cls in range(10):
        idx = (y == cls).nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=g)]
        train_idx.append(idx[:train_per_class])
        val_idx.append(idx[train_per_class : train_per_class + val_per_class])
    train_idx, val_idx = torch.cat(train_idx), torch.cat(val_idx)
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]
