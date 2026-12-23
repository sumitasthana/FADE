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


def add_noise(model, dose, g, keep=None):
    """Add random noise to every weight, with total size `dose`.

    This arm has the same dose as the others but no purpose. It shows what a
    change of this size does by itself.
    `keep` is a vector with one number per weight, 1 or 0. With it, the same
    noise is made first, and then only the part on the weights marked 1 is kept.
    So the real dose is smaller than `dose`.
    """
    old = parameters_to_vector(model.parameters()).detach().clone()
    with torch.no_grad():
        for p in model.parameters():
            # Drawn on the CPU from `g`, so the noise does not depend on the machine.
            p.add_(torch.randn(p.shape, generator=g).to(p.device))
    set_dose(model, old, dose)
    if keep is not None:
        with torch.no_grad():
            delta = parameters_to_vector(model.parameters()) - old
            vector_to_parameters(old + delta * keep, model.parameters())


def find_dead(model, x):
    """Return the dead units of every hidden layer, as a list of (layer number, dead).

    A unit is dead when its output is zero for every picture in `x`.
    `dead` has one True or False per unit. The layer number is the place in
    `model` of the layer whose weights lead INTO these units.
    """
    found = []
    with torch.no_grad():
        for i, layer in enumerate(model):
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                flat = x.transpose(1, -1).reshape(-1, x.shape[1])
                found.append((i - 1, (flat == 0).all(0)))
    return found


def reset_units(model, units, g, silent=False):
    """Give new incoming weights to the marked units. Return how many units were reset.

    `units` is a list of (layer number, marks) as made by `find_dead`.
    Only the weights that lead into a marked unit change. All other weights stay.
    With `silent`, the weights that lead OUT of each marked unit are also set to
    zero. The unit then sends nothing to the next layer at first. For a dead unit
    this means that the answers of the network stay as they were. Training can
    raise these weights again.
    """
    with torch.no_grad():
        for i, marks in units:
            layer = model[i]
            new = copy.deepcopy(layer)
            init_linear(new, g)
            layer.weight[marks] = new.weight[marks]
            layer.bias[marks] = new.bias[marks]
            if silent:
                # The next layer with weights is the one these units send their signal to.
                nxt = next(m for m in model[i + 1:] if hasattr(m, "weight"))
                # After a conv layer the picture is flattened, so one channel
                # feeds several inputs in a row of the next layer. Mark them all.
                nxt.weight[:, marks.repeat_interleave(nxt.weight.shape[1] // len(marks))] = 0
    return sum(int(marks.sum()) for _, marks in units)


def dead_reset(model, x, g, silent=False):
    """Give new incoming weights to every dead unit. Return how many units were reset."""
    return reset_units(model, find_dead(model, x), g, silent)


def pick_units(dead_units, g):
    """Pick the same number of dead and of living units in every layer, at random.

    Return (some dead units, some living units), both in the form of `find_dead`.
    In each layer the number is the number of dead units, but at most half of
    the living units, so that a layer always keeps living units that are not touched.
    """
    some_dead, some_living = [], []
    for i, dead in dead_units:
        k = min(int(dead.sum()), int((~dead).sum()) // 2)
        for marks, out in ((dead, some_dead), (~dead, some_living)):
            places = marks.nonzero().flatten()
            # Drawn on the CPU from `g`, so the choice does not depend on the machine.
            chosen = places[torch.randperm(len(places), generator=g)[:k].to(places.device)]
            picked = torch.zeros_like(marks)
            picked[chosen] = True
            out.append((i, picked))
    return some_dead, some_living


def pick_share(dead_units, share, g):
    """Pick a random share of the dead units in every layer, in the form of `find_dead`.

    Example: share 0.25 and 40 dead units in a layer picks 10 of them.
    """
    out = []
    for i, dead in dead_units:
        places = dead.nonzero().flatten()
        # Drawn on the CPU from `g`, so the choice does not depend on the machine.
        chosen = places[torch.randperm(len(places), generator=g)[:round(share * len(places))].to(places.device)]
        picked = torch.zeros_like(dead)
        picked[chosen] = True
        out.append((i, picked))
    return out


def learn_masks(model, new_units, part):
    """Return which weights may change in the test lesson, for `train.freeze`.

    A unit learns when its incoming weights change. `new_units` marks the units
    that were just woken up, in the form of `find_dead`.
      part "new":  only the new units learn
      part "old":  only all other hidden units learn
      part "head": no hidden unit learns
    The last layer may change in all three cases. It reads the answer out of the
    network, so without it a change in the units could not reach the output.
    """
    marked = dict(new_units)
    last = max(i for i, layer in enumerate(model) if hasattr(layer, "weight"))
    masks = []
    for i, layer in enumerate(model):
        for p in layer.parameters():
            mask = torch.zeros_like(p)
            if i == last:
                mask += 1
            elif part != "head":
                # Weight and bias both have one row per unit.
                mask[marked[i] if part == "new" else ~marked[i]] = 1
            masks.append(mask)
    return masks


def incoming_mask(model, units):
    """Return a vector with one number per weight: 1 for the weights and biases
    that lead into a marked unit, 0 for all others."""
    marked = copy.deepcopy(model)
    with torch.no_grad():
        for p in marked.parameters():
            p.zero_()
        for i, marks in units:
            marked[i].weight[marks] = 1
            marked[i].bias[marks] = 1
    return parameters_to_vector(marked.parameters()).detach()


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
