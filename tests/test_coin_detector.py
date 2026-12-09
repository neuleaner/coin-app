from pathlib import Path

import cv2

from coin_detector import detect_coins


COIN_DIR = Path("sample_images/sample_images/coins")


def test_white_coin_example():
    image_path = COIN_DIR / "coins_01_white.png"
    image = cv2.imread(str(image_path))

    result = detect_coins(image)

    assert result["counts"] == {"10": 1, "50": 1, "100": 2, "500": 1}
    assert result["total_won"] == 760


def test_all_coin_examples_match_answer_totals():
    expected_results = {
        "coins_01_white.png": ({"10": 1, "50": 1, "100": 2, "500": 1}, 760),
        "coins_02_dark.png": ({"10": 2, "50": 1, "100": 3, "500": 2}, 1370),
        "coins_03_old10.png": ({"10": 2, "50": 1, "100": 1, "500": 1}, 670),
        "coins_04_touching.png": ({"10": 1, "50": 1, "100": 1, "500": 1}, 660),
        "coins_05_no500.png": ({"10": 2, "50": 1, "100": 2, "500": 0}, 270),
        "coins_06_light.png": ({"10": 1, "50": 2, "100": 1, "500": 1}, 710),
    }

    for file_name, (expected_counts, expected_total) in expected_results.items():
        image = cv2.imread(str(COIN_DIR / file_name))
        result = detect_coins(image)
        assert result["counts"] == expected_counts, file_name
        assert result["total_won"] == expected_total, file_name
