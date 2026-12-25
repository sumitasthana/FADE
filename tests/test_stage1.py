import copy

import pytest
import torch
from torch.nn.utils import parameters_to_vector

from experiments.stage1 import run_seed, summary
from pu import arms, checkpoint, storage
from pu.model import make_cnn, make_mlp
from pu.rng import gen
from pu.train import dead_units, freeze, train, variety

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


def test_silent_wake_up_keeps_the_answers_of_the_network():
    # Small random pictures in the shape of CIFAR-10, for the CNN.
    pictures = torch.rand(40, 3, 32, 32, generator=gen("test-pictures"))
    for model, x in [(make_mlp(gen("test-model")), X), (make_cnn(gen("test-model")), pictures)]:
        with torch.no_grad():
            model[0].bias[:10].fill_(-1000)  # kills the first 10 units or channels of layer 1
        before = model(x)
        weights = model[0].weight.clone()
        n = arms.dead_reset(model, x, gen("test-dead"), silent=True)
        assert n >= 10
        assert not torch.equal(weights[:10], model[0].weight[:10])  # the dead units are new
        assert torch.allclose(before, model(x), atol=1e-5)  # but nothing they send arrives yet


def test_soft_unlearning_stops_at_guessing():
    vol = torch.tensor([0, 1, 2, 3, 4])
    is_vol = Y < 5
    chances = lambda m: torch.softmax(m(X[is_vol])[:, vol], 1)

    model, old = model_and_old()
    with torch.no_grad():
        model[-1].bias[0] += 5  # the network starts far from equal chances
    far = (chances(model) - 0.2).abs().mean()
    arms.unlearn(model, X[is_vol], Y[is_vol], X[~is_vol], Y[~is_vol], vol, 9.0, 1e-3, 16, 300,
                 gen("test-unlearn"), soft=True)
    # All five volatile chances moved toward 20 percent, which is guessing.
    assert (chances(model) - 0.2).abs().mean() < far / 2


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
    assert got == [("nothing", None), ("head", None), ("dead", None), ("dead_silent", None),
                   ("shrink", 0.1), ("noise", 0.1), ("unlearn", 0.1), ("unlearn_soft", 0.1),
                   ("shrink", 0.2), ("noise", 0.2), ("unlearn", 0.2), ("unlearn_soft", 0.2)]
    assert first["units"][0]["displacement"] == 0
    for unit in first["units"][4:]:
        if unit.get("reached", True):
            assert unit["displacement"] == pytest.approx(unit["dose"], abs=1e-4)
    assert len(summary([first, first])) == 14  # header, 12 arms, the new network


def test_control_arms_split_the_noise_and_reset_equal_numbers():
    model, old = model_and_old()
    with torch.no_grad():
        model[0].bias[:100].fill_(-1000)  # 100 dead units in layer 1
        old = parameters_to_vector(model.parameters()).detach().clone()
    dead = arms.find_dead(model, X)
    assert int(dead[0][1].sum()) >= 100

    # The two parts of the noise add up to the whole noise arm.
    on_dead = arms.incoming_mask(model, dead)
    moved = []
    for keep in (None, on_dead, 1 - on_dead):
        net = copy.deepcopy(model)
        arms.add_noise(net, 0.2, gen("test-noise"), keep)
        moved.append(parameters_to_vector(net.parameters()).detach() - old)
    assert torch.allclose(moved[0], moved[1] + moved[2], atol=1e-6)
    assert moved[1][on_dead == 0].abs().sum() == 0  # nothing outside the dead units moved

    # The same number of dead and of living units is picked, and they do not overlap.
    some_dead, some_living = arms.pick_units(dead, gen("test-pick"))
    for (_, is_dead), (_, d), (_, l) in zip(dead, some_dead, some_living):
        assert d.sum() == l.sum()
        assert not (d & ~is_dead).any() and not (l & is_dead).any()
        assert (~is_dead & ~l).any()  # some living units stay untouched

    cfg = CFG | {"doses": [0.1], "control_noise_dose": 0.1}
    result = run_seed(X, Y, 0, cfg, "cpu")
    last = result["units"][-4:]
    assert [u["arm"] for u in last] == ["dead_some", "living_some", "noise_dead", "noise_living"]
    assert last[0]["units_reset"] == last[1]["units_reset"]
    whole = next(u for u in result["units"] if u["arm"] == "noise")["displacement"]
    assert last[2]["displacement"] ** 2 + last[3]["displacement"] ** 2 == pytest.approx(whole ** 2, rel=1e-3)
    assert len(summary([result])) == 2 + len(result["units"])


def test_frozen_weights_do_not_change_in_the_lesson():
    model, _ = model_and_old()
    with torch.no_grad():
        model[0].bias[:100].fill_(-1000)  # 100 dead units in layer 1
    dead = arms.find_dead(model, X)
    arms.reset_units(model, dead, gen("test-dead"), silent=True)
    for part in ("new", "old", "head"):
        masks = arms.learn_masks(model, dead, part)
        trial = copy.deepcopy(model)
        freeze(trial, masks)
        train(trial, torch.optim.Adam(trial.parameters(), lr=1e-3), X, Y, 1, 16, gen("test-train"))
        for before, after, mask in zip(model.parameters(), trial.parameters(), masks):
            assert torch.equal(before[mask == 0], after[mask == 0])  # frozen: exactly the same
            assert not torch.equal(before[mask == 1], after[mask == 1]) or mask.sum() == 0

    # "new" and "old" split the hidden units, and the last layer learns in every case.
    new, old_, head = (arms.learn_masks(model, dead, p) for p in ("new", "old", "head"))
    for a, b in zip(new[:-2], old_[:-2]):
        assert torch.equal(a + b, torch.ones_like(a))
    assert all(m.sum() == 0 for m in head[:-2]) and all((m == 1).all() for m in head[-2:])


def test_pick_share_picks_that_share_of_the_dead_units():
    model, _ = model_and_old()
    with torch.no_grad():
        model[0].bias[:100].fill_(-1000)
    dead = arms.find_dead(model, X)
    for share in (0.1, 0.5, 1.0):
        for (_, is_dead), (_, picked) in zip(dead, arms.pick_share(dead, share, gen("test-share"))):
            assert int(picked.sum()) == round(share * int(is_dead.sum()))
            assert not (picked & ~is_dead).any()


def test_share_and_learn_arms_are_in_the_result():
    cfg = CFG | {"doses": [], "wake_shares": [0.5, 1.0], "learn_parts": ["new", "old", "head"]}
    result = run_seed(X, Y, 0, cfg, "cpu")
    assert result == run_seed(X, Y, 0, cfg, "cpu")
    got = [(u["arm"], u.get("share")) for u in result["units"]]
    assert got == [("nothing", None), ("head", None), ("dead", None), ("dead_silent", None),
                   ("dead_share", 0.5), ("dead_share", 1.0),
                   ("learn_new", None), ("learn_old", None), ("learn_head", None)]
    silent, full = result["units"][3], result["units"][5]
    # Waking 100 percent of the dead units is the silent start again, with the same new weights.
    assert full["p"] == silent["p"] and full["units_reset"] == silent["units_reset"]
    assert len(summary([result])) == 2 + len(result["units"])


def test_run_seed_works_on_tier_m():
    pictures = torch.rand(400, 3, 32, 32, generator=gen("test-pictures"))
    cfg = CFG | {"tier": "M", "doses": [0.1], "control_noise_dose": 0.1, "wake_shares": [0.5],
                 "learn_parts": ["new", "old", "head"], "curve_epochs": 2, "pretrain_epochs": 1}
    first = run_seed(pictures, Y, 0, cfg, "cpu")
    assert first == run_seed(pictures, Y, 0, cfg, "cpu")
    assert len(first["units"]) == 16
    assert first["units_per_layer"] == [32, 64, 256]


def test_variety_counts_independent_signals():
    x = torch.zeros(6, 5)
    x[0, 0] = x[1, 1] = x[2, 2] = 1  # three units with their own signal, two dead units
    assert variety(torch.nn.Sequential(torch.nn.ReLU()), x) == [pytest.approx(3)]
    x = torch.ones(6, 5)  # five units that all respond alike
    assert variety(torch.nn.Sequential(torch.nn.ReLU()), x) == [pytest.approx(1)]


def test_long_lesson_starts_where_the_short_lesson_ends():
    cfg = CFG | {"doses": [], "curve_epochs": 2, "pretrain_epochs": 1}
    result = run_seed(X, Y, 0, cfg, "cpu")
    assert result == run_seed(X, Y, 0, cfg, "cpu")
    first_epoch = {name: [c[0] for c in runs] for name, runs in result["curves"].items()}
    assert first_epoch["nothing"] == result["units"][0]["p"]
    assert first_epoch["dead_silent"] == result["units"][3]["p"]
    assert first_epoch["fresh"] == result["fresh"]
    assert all(len(c) == 2 for runs in result["curves"].values() for c in runs)
    assert result["units_per_layer"] == [256, 256, 256]
    assert all(len(r) == 3 for r in result["variety"].values())
    # Header, 4 arms, new network; then 3 lines and 4 curves; then 2 lines and 4 rank rows.
    assert len(summary([result])) == 6 + 1 + 3 + 4 + 1 + 2 + 4


def test_training_on_after_the_repair_continues_the_old_training():
    cfg = CFG | {"doses": [], "after_tasks": 2}
    result = run_seed(X, Y, 0, cfg, "cpu")
    assert result == run_seed(X, Y, 0, cfg, "cpu")
    assert [s["task"] for s in result["after"]["fresh"]] == [2, 3]
    # The old network trained on by one task is the network a run with a later repair point
    # trains: same labels, batch order and optimizer state. So it gets the same P.
    later = run_seed(X, Y, 0, cfg | {"point": 2, "after_tasks": 0}, "cpu")
    assert result["after"]["nothing"][0]["p"] == later["units"][0]["p"]
    # Header, 4 arms, new network; then 3 lines, 3 networks, wins; then 3 lines, 3 networks.
    assert len(summary([result])) == 6 + 3 + 3 + 1 + 3 + 3
