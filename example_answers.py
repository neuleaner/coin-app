import csv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
COIN_ANSWERS_PATH = BASE_DIR / "sample_images" / "sample_images" / "coins" / "answers.csv"
DIFF_ANSWERS_PATH = BASE_DIR / "sample_images" / "sample_images" / "diff" / "answers.csv"


def load_coin_answers(path=COIN_ANSWERS_PATH):
    required_columns = {
        "file", "n_10", "n_50", "n_100", "n_500", "count", "total_won", "note"
    }
    with Path(path).open("r", encoding="utf-8-sig", newline="") as answer_file:
        reader = csv.DictReader(answer_file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError("동전 정답 CSV의 필수 열이 없습니다.")

        rows = list(reader)
        for row in rows:
            for column in ("n_10", "n_50", "n_100", "n_500", "count", "total_won"):
                row[column] = int(row[column])
        return rows


def parse_difference_boxes(box_text):
    boxes = []
    if not box_text.strip():
        return boxes

    for box in box_text.split(";"):
        parts = [int(value.strip()) for value in box.split(",")]
        if len(parts) != 4:
            raise ValueError("차이 사각형은 x,y,w,h 형식이어야 합니다.")
        boxes.append(tuple(parts))
    return boxes


def load_diff_answers(path=DIFF_ANSWERS_PATH):
    required_columns = {"pair", "n_diff", "boxes", "note"}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as answer_file:
        reader = csv.DictReader(answer_file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError("틀린 그림 정답 CSV의 필수 열이 없습니다.")

        rows = list(reader)
        for row in rows:
            row["n_diff"] = int(row["n_diff"])
            row["boxes"] = parse_difference_boxes(row["boxes"])
            if len(row["boxes"]) != row["n_diff"]:
                raise ValueError("차이 개수와 사각형 개수가 일치하지 않습니다.")
        return rows
