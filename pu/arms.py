"""The repair methods of Stage 1. Each one changes a network in place.

An "arm" is one repair method that we compare with the others.
The "dose" of a change is how far the weights moved, as a share of their size:
    dose = size of (new weights minus old weights) / size of old weights
Example: dose 0.10 means the weights moved by 10 percent of their size.
Size is the usual length of a vector: square all numbers, add them, take the root.
All weights and biases of the network count as one long vector.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from pu.model import init_linear


def displacement(model, old):
    """Return the dose that turns the weight vector `old` into the weights of `model`."""
    return ((parameters_to_vector(model.parameters()) - old).norm() / old.norm()).item()


def set_dose(model, old, dose):
    """Keep the direction of the change from `old`, but make its size exactly `dose`."""
    with torch.no_grad():
        delta = parameters_to_vector(model.parameters()) - old
        delta *= dose * old.norm() / delta.norm()
        vector_to_parameters(old + delta, model.parameters())


def shrink(model, dose):
    """Multiply every weight by the same number, a little below 1.

    Multiplying by (1 - dose) moves the weights by exactly `dose`.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1 - dose)


def add_noise(model, dose, g):
    """Add random noise to every weight, with total size `dose`.

    This arm has the same dose as the others but no purpose. It shows what a
    change of this size does by itself.
    """
    old = parameters_to_vector(model.parameters()).detach().clone()
    with torch.no_grad():
        for p in model.parameters():
            # Drawn on the CPU from `g`, so the noise does not depend on the machine.
            p.add_(torch.randn(p.shape, generator=g).to(p.device))
    set_dose(model, old, dose)


def dead_reset(model, x, g, silent=False):
    """Give new incoming weights to every dead unit. Return how many units were reset.

    A unit is dead when its output is zero for every picture in `x`.
    Only the weights that lead into a dead unit change. All other weights stay.
    With `silent`, the weights that lead OUT of each dead unit are also set to
    zero. A woken unit then sends nothing to the next layer at first, so the
    answers of the network stay as they were. Training can raise these weights again.
    """
    # Find the dead units first, on the network as it is now.
    found = []
    with torch.no_grad():
        for i, layer in enumerate(model):
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                flat = x.transpose(1, -1).reshape(-1, x.shape[1])
                # The next layer with weights is the one these units send their signal to.
                nxt = next(m for m in model[i + 1:] if hasattr(m, "weight"))
                found.append((model[i - 1], (flat == 0).all(0), nxt))
        for layer, dead, nxt in found:
            new = copy.deepcopy(layer)
            init_linear(new, g)
            layer.weight[dead] = new.weight[dead]
            layer.bias[dead] = new.bias[dead]
            if silent:
                # After a conv layer the picture is flattened, so one channel
                # feeds several inputs in a row of the next layer. Mark them all.
                nxt.weight[:, dead.repeat_interleave(nxt.weight.shape[1] // len(dead))] = 0
    return sum(int(dead.sum()) for _, dead, _ in found)


def unlearn(model, x_vol, old_labels, x_stable, y_stable, vol, dose, lr, batch, max_steps, g,
            soft=False):
    """Make the network forget the old labels of the volatile pictures.

    Each step does two things at once:
      it RAISES the loss on the volatile pictures with their old labels, looking
      only at the five volatile outputs. This is the forgetting part.
      it LOWERS the loss on stable pictures, so that stable knowledge is kept.
    With `soft`, the forgetting part has a limit: it pushes the five volatile
    outputs toward equal chances, which is plain guessing, and no further.
    Without it the network can end up worse than guessing (finding F012).
    It stops when the weights have moved by `dose`, and then sets the dose exactly.
    Return (steps used, reached). `reached` is False when `max_steps` ran out first.
    Then the weights are left where they are, with a smaller dose.
    """
    old = parameters_to_vector(model.parameters()).detach().clone()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # The old label of each picture as a position among the five volatile outputs.
    position = (old_labels[:, None] == vol[None, :]).float().argmax(1)
    for step in range(1, max_steps + 1):
        i = torch.randint(len(x_vol), (batch,), generator=g).to(x_vol.device)
        j = torch.randint(len(x_stable), (batch,), generator=g).to(x_vol.device)
        out = model(x_vol[i])[:, vol]
        # Soft: the loss is lowest when all five chances are equal.
        forget = -F.log_softmax(out, 1).mean() if soft else -F.cross_entropy(out, position[i])
        loss = forget + F.cross_entropy(model(x_stable[j]), y_stable[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if displacement(model, old) >= dose:
            set_dose(model, old, dose)
            return step, True
    return max_steps, False
