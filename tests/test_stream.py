from pu.stream import make_schedule, volatile_classes


def test_schedule_rules():
    for seed in range(10):
        vol = volatile_classes(seed)
        schedule = make_schedule(seed, 20)
        assert len(schedule) == 20
        for task, labels in enumerate(schedule):
            for cls in range(10):
                if cls not in vol:
                    # A stable class always keeps its own label.
                    assert labels[cls] == cls
            # Volatile classes only swap labels among themselves.
            assert sorted(labels[c] for c in vol) == sorted(vol)
            if task > 0:
                # No volatile class keeps its label from the task before.
                assert all(labels[c] != schedule[task - 1][c] for c in vol)


def test_each_class_serves_in_both_roles():
    for cls in range(10):
        assert sum(cls in volatile_classes(seed) for seed in range(10)) == 5


def test_same_seed_gives_same_schedule():
    assert make_schedule(3, 20) == make_schedule(3, 20)
    assert make_schedule(3, 20) != make_schedule(4, 20)


def test_picture_labels_change_only_volatile_pictures():
    import torch

    from pu.stream import picture_labels

    y = torch.arange(1000) % 10
    vol = torch.tensor(volatile_classes(3))
    is_vol = torch.isin(y, vol)
    first = picture_labels(y, 3, 0)
    # Stable pictures keep their class. Volatile pictures get volatile labels only.
    assert torch.equal(first[~is_vol], y[~is_vol])
    assert torch.isin(first[is_vol], vol).all()
    # Pictures of one class get different labels, so the labels are per picture.
    assert len(first[y == vol[0]].unique()) > 1
    # The draw repeats for the same task and changes for the next task.
    assert torch.equal(first, picture_labels(y, 3, 0))
    assert not torch.equal(first, picture_labels(y, 3, 1))
