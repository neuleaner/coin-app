from example_answers import load_coin_answers, load_diff_answers


def test_coin_answers_have_six_examples():
    rows = load_coin_answers()

    assert len(rows) == 6
    assert all(row["count"] == sum(
        row[name] for name in ("n_10", "n_50", "n_100", "n_500")
    ) for row in rows)


def test_coin_answers_use_expected_totals():
    rows = {row["file"]: row for row in load_coin_answers()}

    assert rows["coins_01_white.png"]["total_won"] == 760
    assert rows["coins_02_dark.png"]["total_won"] == 1370
    assert rows["coins_03_old10.png"]["total_won"] == 670
    assert rows["coins_04_touching.png"]["total_won"] == 660
    assert rows["coins_05_no500.png"]["total_won"] == 270
    assert rows["coins_06_light.png"]["total_won"] == 710


def test_diff_answers_have_two_pairs():
    rows = load_diff_answers()

    assert len(rows) == 2
    assert all(row["n_diff"] == len(row["boxes"] ) == 5 for row in rows)


def test_diff_answer_boxes_are_four_integers():
    rows = load_diff_answers()

    for row in rows:
        for box in row["boxes"]:
            assert len(box) == 4
            assert all(isinstance(value, int) for value in box)
