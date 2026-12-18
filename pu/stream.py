import torch

from pu.rng import gen


def volatile_classes(seed):
    """Return the 5 classes whose labels change at every task.

    The split rotates with the seed. Over any 10 seeds in a row, each class
    is volatile 5 times and stable 5 times.
    """
    return [(seed + i) % 10 for i in range(5)]


def picture_labels(y, seed, task):
    """Return the training labels of one task for the harder stream.

    `y` holds the true class of every picture. A picture of a stable class
    keeps its class number as its label. Every picture of a volatile class
    gets its own random label, drawn from the 5 volatile labels. So two
    pictures of the same class can have different labels, and the network
    can only learn them by heart. The draw is new at every task.
    """
    vol = torch.tensor(volatile_classes(seed))
    is_vol = torch.isin(y, vol)
    pick = torch.randint(5, (int(is_vol.sum()),), generator=gen(seed, task, "labels"))
    labels = y.clone()
    labels[is_vol] = vol[pick]
    return labels


def make_schedule(seed, n_tasks):
    """Return the label of every class at every task: schedule[task][class].

    A stable class always keeps its own number as its label.
    Volatile classes swap labels among themselves at every task.
    No volatile class keeps the same label in two tasks in a row.
    """
    vol = volatile_classes(seed)
    g = gen(seed, "schedule")
    schedule = []
    prev = None
    for _ in range(n_tasks):
        # Draw random orders until none of the 5 labels stays in place.
        while True:
            perm = [vol[i] for i in torch.randperm(5, generator=g).tolist()]
            if prev is None or all(a != b for a, b in zip(perm, prev)):
                break
        labels = list(range(10))
        for cls, label in zip(vol, perm):
            labels[cls] = label
        schedule.append(labels)
        prev = perm
    return schedule
