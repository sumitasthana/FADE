from experiments.stage0_trend import summarize


def row(task, warm, fresh):
    return {"task": task, "warm": warm, "fresh": fresh, "headreset": fresh}


def test_summary_finds_where_the_loss_starts_and_counts_each_half():
    # Seed 0 loses 20 points from task 2 on. Seed 1 never loses anything.
    results = [
        {"seed": 0, "rows": [row(0, 80, 80), row(1, 80, 80), row(2, 60, 80), row(3, 60, 80)]},
        {"seed": 1, "rows": [row(t, 80, 80) for t in range(4)]},
    ]
    text = summarize(results, gap_points=10)
    assert "| 0 | task 2 | 0 of 2 | 2 of 2 | +10.0 | 60.0 | +0.0 |" in text
    assert "| 1 | never | 0 of 2 | 0 of 2 | +0.0 | 80.0 | +0.0 |" in text
    assert "| 2 | 70.0 | 80.0 | 80.0 | +10.0 | 1 of 2 |" in text
    assert "second half: 2 of 4." in text
