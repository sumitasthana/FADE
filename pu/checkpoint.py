"""Save and fetch a network in the middle of its training, in the R2 bucket.

A checkpoint is a saved copy of the network weights and of the optimizer
state at the end of one task. With it, a later experiment can start from that
task and does not have to train the network again.

A checkpoint belongs to a training recipe, not to one experiment or code tag.
Two runs with the same recipe, seed and task share the same checkpoint. The
recipe is the list of settings in RECIPE below. Settings that only change how
we measure, like the length of the test lesson, are not part of it.
"""

import hashlib
import json

import torch

from pu import storage

# Raise this number when the training code changes in a way that changes the
# trained weights. Old checkpoints are then no longer found, which is what we want.
TRAINING_VERSION = 1

# The settings that decide what the trained weights are.
RECIPE = ("tier", "epochs_per_task", "lr", "batch", "train_per_class", "volatile_labels")


def key(cfg, seed, task):
    """Return the name of the checkpoint in the bucket for this recipe, seed and task."""
    recipe = {name: cfg.get(name) for name in RECIPE} | {"tier": cfg.get("tier", "S")}
    text = json.dumps([TRAINING_VERSION, recipe], sort_keys=True)
    # A short fingerprint of the recipe. The same recipe always gives the same one.
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return f"fade/checkpoints/{digest}/seed{seed}/task{task}.pt"


def save(model, opt, cfg, seed, task, path):
    """Save the state after `task` to the local file `path` and copy it to the bucket."""
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "recipe": {name: cfg.get(name) for name in RECIPE}, "seed": seed, "task": task}, path)
    storage.upload(path, key(cfg, seed, task))


def load(model, opt, cfg, seed, task, path):
    """Fetch the state after `task` and put it into `model` and `opt`.

    Return True if the bucket had this checkpoint, False if not.
    """
    if not storage.download(key(cfg, seed, task), path):
        return False
    state = torch.load(path, map_location=next(model.parameters()).device, weights_only=True)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    return True
