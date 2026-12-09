from pathlib import Path

import cv2

from diff_detector import detect_differences
from example_answers import load_diff_answers


DIFF_DIR = Path("sample_images/sample_images/diff")


def box_center(box):
    x_coord, y_coord, width, height = box
    return x_coord + width / 2, y_coord + height / 2


def test_diff_examples_find_answer_regions():
    answers = {row["pair"]: row["boxes"] for row in load_diff_answers()}

    for pair in ("diff_01", "diff_02"):
        image_a = cv2.imread(str(DIFF_DIR / f"{pair}_a.png"))
        image_b = cv2.imread(str(DIFF_DIR / f"{pair}_b.png"))

        candidates = detect_differences(image_a, image_b)
        assert len(candidates) == 5, (pair, candidates)

        matched_answer_count = 0
        for answer_box in answers[pair]:
            ax, ay, aw, ah = answer_box
            answer_center = (ax + aw / 2, ay + ah / 2)
            if any(
                ((box_center(candidate)[0] - answer_center[0]) ** 2
                 + (box_center(candidate)[1] - answer_center[1]) ** 2) ** 0.5 <= 90
                for candidate in candidates
            ):
                matched_answer_count += 1

        assert matched_answer_count >= 3, (pair, candidates, matched_answer_count)
