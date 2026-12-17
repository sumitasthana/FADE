import hashlib

import torch


def gen(*key):
    """Return a random generator that depends only on `key`.

    Example: gen(seed, task, "probe"). Each random choice gets its own key,
    so one choice can never change the random numbers of another.
    Python's built-in hash() changes between runs, so we use sha256.
    """
    digest = hashlib.sha256(repr(key).encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "big") % 2**63)
