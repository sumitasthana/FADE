import copy

import pytest
import torch
from torch.nn.utils import parameters_to_vector

from experiments.stage1 import run_seed, summary
from pu import arms, checkpoint, storage
from pu.model import make_mlp
from pu.rng import gen
from pu.train import dead_units

# Small random data, so the tests need no download and run in seconds.
X = torch.rand(400, 784, generator=gen("test-x"))
Y = torch.arange(400) % 10
CFG = {"point": 1, "epochs_per_task": 1, "probe_epochs": 1, "probe_repeats": 2, "lr": 1e-3,
       "batch": 16, "train_per_class": 20, "val_per_class": 10, "doses": [0.1, 0.2],
       "unlearn_max_steps": 200}


def model_and_old():
    model = make_mlp(gen("test-model"))
    return model, parameters_to_vector(model.parameters()).detach().clone()


def test_shrink_and_noise_move_the_weights_by_exactly_the_dose():
    model, old = model_and_old()
    arms.shrink(model, 0.2)
    assert arms.displacement(model, old) == pytest.approx(0.2, abs=1e-5)

    model, old = model_and_old()
    arms.add_noise(model, 0.2, gen("test-noise"))
    assert arms.displacement(model, old) == pytest.approx(0.2, abs=1e-5)


def test_unlearn_stops_at_the_dose_and_reports_a_missed_dose():
    vol = torch.tensor([0, 1, 2, 3, 4])
    is_vol = Y < 5
    args = (X[is_vol], Y[is_vol], X[~is_vol], Y[~is_vol], vol)

    model, old = model_and_old()
    steps, reached = arms.unlearn(model, *args, 0.05, 1e-3, 16, 500, gen("test-unlearn"))
    assert reached and steps < 500
    assert arms.displacement(model, old) == pytest.approx(0.05, abs=1e-5)

    model, old = model_and_old()
    steps, reached = arms.unlearn(model, *args, 0.9, 1e-3, 16, 3, gen("test-unlearn"))
    assert not reached and steps == 3
    assert 0 < arms.displacement(model, old) < 0.9


def test_dead_reset_changes_only_dead_units():
    model, _ = model_and_old()
    with torch.no_grad():
        model[0].bias[:100].fill_(-1000)  # kills the first 100 units of layer 1
    before = copy.deepcopy(model.state_dict())
    dead_before = dead_units(model, X)[0]
    n = arms.dead_reset(model, X, gen("test-dead"))
    after = model.state_dict()
    assert n >= 100
    assert dead_units(model, X)[0] < dead_before
    assert not torch.equal(before["0.weight"][:100], after["0.weight"][:100])
    # Unit 200 of layer 1 was alive, so its weights stay.
    assert torch.equal(before["0.weight"][200], after["0.weight"][200])


def test_checkpoints_are_reused_and_give_the_same_result(tmp_path, monkeypatch):
    import shutil

    # A folder plays the bucket, so the test needs no network.
    bucket = tmp_path / "bucket"

    def upload(path, key):
        (bucket / key).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, bucket / key)

    def download(key, path):
        if not (bucket / key).exists():
            return False
        shutil.copy(bucket / key, path)
        return True

    monkeypatch.setattr(storage, "upload", upload)
    monkeypatch.setattr(storage, "download", download)

    first = run_seed(X, Y, 0, CFG, "cpu", tmp_path / "c.pt")
    assert first == run_seed(X, Y, 0, CFG, "cpu")  # saving does not change the result
    recipe = CFG | {"volatile_labels": "per_picture"}
    assert (bucket / checkpoint.key(recipe, 0, 1)).exists()

    # Second run: the stream must not be trained again. Only the short lessons train.
    import experiments.stage1 as stage1
    monkeypatch.setattr(stage1, "train", lambda *a, **k: pytest.fail("the stream was trained again"))
    assert first == run_seed(X, Y, 0, CFG, "cpu", tmp_path / "c.pt")

    # Another recipe or seed must not find these checkpoints.
    assert checkpoint.key(recipe, 0, 1) != checkpoint.key(recipe | {"lr": 0.01}, 0, 1)
    assert checkpoint.key(recipe, 0, 1) != checkpoint.key(recipe, 1, 1)
    # A setting that only changes the measurement gives the same checkpoint.
    assert checkpoint.key(recipe, 0, 1) == checkpoint.key(recipe | {"probe_epochs": 5}, 0, 1)


def test_run_seed_is_repeatable_and_has_every_arm():
    first = run_seed(X, Y, 0, CFG, "cpu")
    assert first == run_seed(X, Y, 0, CFG, "cpu")
    got = [(u["arm"], u["dose"]) for u in first["units"]]
    assert got == [("nothing", None), ("head", None), ("dead", None),
                   ("shrink", 0.1), ("noise", 0.1), ("unlearn", 0.1),
                   ("shrink", 0.2), ("noise", 0.2), ("unlearn", 0.2)]
    assert first["units"][0]["displacement"] == 0
    for unit in first["units"][3:]:
        if unit.get("reached", True):
            assert unit["displacement"] == pytest.approx(unit["dose"], abs=1e-4)
    assert len(summary([first, first])) == 11  # header, 9 arms, the new network
