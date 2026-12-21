import copy

import torch

from experiments.stage0 import run_seed
from pu.data import split
from pu.model import make_cnn, make_mlp
from pu.rng import gen
from pu.train import dead_units, probe

# Small random data, so the tests need no download and run in seconds.
X = torch.rand(400, 784, generator=gen("test-x"))
Y = torch.arange(400) % 10
CFG = {"n_tasks": 2, "epochs_per_task": 1, "probe_epochs": 1, "lr": 1e-3, "batch": 16,
       "train_per_class": 20, "val_per_class": 10, "gap_points": 10}


def test_probe_does_not_change_the_model():
    model = make_mlp(gen("test-model"))
    before = copy.deepcopy(model.state_dict())
    probe(model, X, Y, X, Y, epochs=1, batch=16, lr=1e-3, g=gen("test-probe"))
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_train_and_validation_do_not_overlap():
    idx = torch.arange(400).float().unsqueeze(1)  # each "image" is its own index
    x_tr, y_tr, x_va, y_va = split(idx, Y, 0, 20, 10)
    assert not set(x_tr.flatten().tolist()) & set(x_va.flatten().tolist())
    assert torch.bincount(y_tr).tolist() == [20] * 10
    assert torch.bincount(y_va).tolist() == [10] * 10


def test_run_seed_is_repeatable():
    first = run_seed(X, Y, 0, CFG, "cpu")
    second = run_seed(X, Y, 0, CFG, "cpu")
    assert first == second
    assert len(first["rows"]) == 2

    assert {"stable", "weight_size", "dead_units"} <= set(first["rows"][0])


def test_dead_units_are_counted():
    model = make_mlp(gen("test-model"))
    assert dead_units(model, X)[0] < 50
    # A large negative bias makes every unit of the first layer give zero.
    with torch.no_grad():
        model[0].bias.fill_(-1000)
    assert dead_units(model, X)[0] == 100


def test_dead_units_in_a_cnn_are_counted_per_channel():
    x = torch.rand(8, 3, 32, 32, generator=gen("test-x-m"))
    model = make_cnn(gen("test-model"))
    shares = dead_units(model, x)
    assert len(shares) == 3  # two convolution layers and one hidden linear layer
    with torch.no_grad():
        model[0].bias[:16].fill_(-1000)  # kills 16 of the 32 channels of layer 1
    assert dead_units(model, x)[0] == 50


def test_tier_m_runs_and_is_repeatable():
    x = torch.rand(400, 3, 32, 32, generator=gen("test-x-m"))
    cfg = CFG | {"tier": "M", "volatile_labels": "per_picture", "head_gap_points": 10}
    first = run_seed(x, Y, 0, cfg, "cpu")
    assert first == run_seed(x, Y, 0, cfg, "cpu")
    assert len(first["rows"][0]["weight_size"]) == 4


def test_early_stop_only_when_the_gate_is_lost():
    from experiments.stage0 import cannot_pass

    cfg = {"seeds": list(range(10))}
    passed, failed = {"passed": True}, {"passed": False}
    assert not cannot_pass([failed, failed], cfg)  # 8 of 10 is still possible
    assert cannot_pass([failed, passed, failed, failed], cfg)  # at most 7 can pass now
    assert not cannot_pass([passed] * 9, cfg)  # a won gate never stops the run early


def test_gate_with_two_rules_needs_both():
    from experiments.stage0 import row_passes

    repaired = {"warm": 40, "fresh": 85, "headreset": 84}
    not_repaired = {"warm": 40, "fresh": 85, "headreset": 55}
    one_rule = {"gap_points": 10}
    two_rules = {"gap_points": 10, "head_gap_points": 10}
    assert row_passes(repaired, one_rule)
    assert not row_passes(repaired, two_rules)
    assert row_passes(not_repaired, two_rules)


def test_harder_stream_runs_and_is_repeatable():
    cfg = CFG | {"volatile_labels": "per_picture", "head_gap_points": 10}
    first = run_seed(X, Y, 0, cfg, "cpu")
    assert first == run_seed(X, Y, 0, cfg, "cpu")
    assert first != run_seed(X, Y, 0, CFG, "cpu")
